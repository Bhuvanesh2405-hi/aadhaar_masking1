"""
ocr_engine.py — PaddleOCR singleton + PDF/image primitives.

Everything that touches raw pixels, PNG bytes, or PaddleOCR lives here.
No Aadhaar logic, no S3, no FastAPI.

Public API
──────────
  warmup()                     → pre-load OCR engine at startup
  run_ocr(png_bytes)           → list[dict]   word dicts {text, conf, polygon}
  render_page(page)            → bytes        PNG at 2× scale
  rotate_png(png, angle)       → bytes        clockwise 90/180/270
  sharpness(png)               → float        Laplacian variance (Gate 2)
  image_dims(png)              → (w, h)       pixel dimensions
  words_to_text(words)         → str          space-joined OCR words
  conf_stats(words)            → dict         {min, mean, max} confidence

PaddleOCR models (v3, pinned)
──────────────────────────────
  Detection  : en_PP-OCRv5_mobile_det
  Recognition: en_PP-OCRv5_mobile_rec
  Orientation: PP-LCNet_x1_0_textline_ori   (textline orientation classifier)

These are the same models used in the production batch pipeline
(aadhaar_processor.py).  v2 fallback uses the classic use_angle_cls API.
"""

from __future__ import annotations

import logging

import cv2
import fitz
import numpy as np

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

OCR_MIN_CONFIDENCE: float = 0.70
_RENDER_SCALE:      int   = 2
_MAX_PNG_BYTES:     int   = 5 * 1024 * 1024   # 5 MB — cap render size


# ─────────────────────────────────────────────────────────────────────────────
# PaddleOCR version detection
# ─────────────────────────────────────────────────────────────────────────────

def _paddle_major() -> int:
    try:
        import paddleocr
        return int(paddleocr.__version__.split(".")[0])
    except Exception:
        return 2


_PADDLE_V3: bool = _paddle_major() >= 3

# ─────────────────────────────────────────────────────────────────────────────
# Singleton
# ─────────────────────────────────────────────────────────────────────────────

_ocr_engine = None


def _get_ocr():
    """
    Return the global PaddleOCR engine, initialising it on first call.

    Always keep --workers 1 in uvicorn.  PaddleOCR's singleton is not
    thread-safe across threads in the same process; multiple OS processes
    (gunicorn workers) are fine — each creates its own engine.
    """
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine

    logger.info("[OCR] Initialising PaddleOCR (%s) …", "v3+" if _PADDLE_V3 else "v2.x")
    from paddleocr import PaddleOCR

    if _PADDLE_V3:
        # ── v3: named model parameters ─────────────────────────────────────
        # use_doc_orientation_classify=False — we rotate pages ourselves in
        #   the 4-orientation loop; doc-level orientation classifier conflicts.
        # use_doc_unwarping=False — adds latency, not needed for flat scans.
        # use_textline_orientation=True — per-textline orientation via
        #   PP-LCNet_x1_0_textline_ori, handles individual rotated text lines
        #   (e.g. a rotated Aadhaar card pasted next to upright text).
        # text_detection_model_name / text_recognition_model_name — fastest
        #   mobile models with best digit accuracy for Aadhaar cards; same
        #   models pinned in aadhaar_processor.py.
        _ocr_engine = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            textline_orientation_model_name="PP-LCNet_x1_0_textline_ori",
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="en_PP-OCRv5_mobile_rec",
            lang="en",
        )
    else:
        # ── v2: classic API ─────────────────────────────────────────────────
        _ocr_engine = PaddleOCR(
            use_angle_cls=True,
            lang="en",
            use_gpu=False,
            show_log=False,
        )

    logger.info("[OCR] PaddleOCR ready (%s).", "v3+" if _PADDLE_V3 else "v2.x")
    return _ocr_engine


def warmup() -> None:
    """Pre-load the OCR engine at startup so the first request is not slow."""
    _get_ocr()


def is_ready() -> bool:
    """True once the engine has been initialised."""
    return _ocr_engine is not None


def paddle_version() -> str:
    try:
        import paddleocr
        return paddleocr.__version__
    except Exception:
        return "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# OCR — normalised word-dict output for both API versions
# ─────────────────────────────────────────────────────────────────────────────

def run_ocr(png_bytes: bytes) -> list[dict]:
    """
    Run OCR on raw PNG bytes.

    Returns a list of word dicts:
        "text"    : str           — recognised text
        "conf"    : float         — confidence in [0, 1]
        "polygon" : list[tuple]   — 4 corner points [(x, y), ...]

    Words with confidence < OCR_MIN_CONFIDENCE are silently dropped.
    Returns [] on empty image or engine error.
    """
    ocr = _get_ocr()

    arr = np.frombuffer(png_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        logger.warning("[OCR] imdecode returned None — empty or corrupt PNG.")
        return []

    words: list[dict] = []
    try:
        if _PADDLE_V3:
            results = ocr.predict(img)
            if not results:
                return words
            for res in results:
                if res is None:
                    continue
                texts  = res.get("rec_texts",  []) or []
                scores = res.get("rec_scores", []) or []
                polys  = res.get("rec_polys",  []) or []
                for text, score, poly in zip(texts, scores, polys):
                    score = float(score)
                    if score >= OCR_MIN_CONFIDENCE:
                        words.append({
                            "text":    str(text).strip(),
                            "conf":    score,
                            "polygon": [tuple(pt) for pt in poly],
                        })
        else:
            results = ocr.ocr(img)
            if not results or results[0] is None:
                return words
            for line in results[0]:
                if line is None:
                    continue
                polygon, (text, conf) = line
                conf = float(conf)
                if conf >= OCR_MIN_CONFIDENCE:
                    words.append({
                        "text":    str(text).strip(),
                        "conf":    conf,
                        "polygon": [tuple(pt) for pt in polygon],
                    })
    except Exception as exc:
        logger.error("[OCR] Engine error: %s", exc, exc_info=True)

    return words


# ─────────────────────────────────────────────────────────────────────────────
# PDF rendering
# ─────────────────────────────────────────────────────────────────────────────

def render_page(page: fitz.Page) -> bytes:
    """
    Render a PDF page to PNG bytes at 2× scale (≈150-200 DPI on A4).
    Falls back to 1.5× and 1× if the PNG would exceed 5 MB.
    """
    last_png = b""
    for scale in (_RENDER_SCALE, 1.5, 1.0):
        mat = fitz.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        png = pix.tobytes("png")
        last_png = png
        if len(png) < _MAX_PNG_BYTES:
            return png
    logger.warning("[OCR] Page render >5 MB even at 1× — using anyway.")
    return last_png


# ─────────────────────────────────────────────────────────────────────────────
# Image helpers
# ─────────────────────────────────────────────────────────────────────────────

def rotate_png(png_bytes: bytes, angle: int) -> bytes:
    """
    Rotate a PNG clockwise by angle° (must be 0 / 90 / 180 / 270).

    Used by the 4-orientation OCR loop so rotated Aadhaar cards
    (landscape, upside-down, etc.) can be read without touching the PDF.
    Returns original bytes unchanged when angle == 0 or decode fails.
    """
    if angle == 0:
        return png_bytes
    arr = np.frombuffer(png_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return png_bytes
    flags = {90: cv2.ROTATE_90_CLOCKWISE,
             180: cv2.ROTATE_180,
             270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    flag = flags.get(angle)
    if flag is None:
        return png_bytes
    rotated = cv2.rotate(img, flag)
    ok, buf  = cv2.imencode(".png", rotated)
    return buf.tobytes() if ok else png_bytes


def sharpness(png_bytes: bytes) -> float:
    """
    Laplacian variance of the image — low values mean blurry / blank page.
    Gate 2 thresholds: 5.0 (detection), 30.0 (masking).
    Returns 0.0 on decode failure.
    """
    arr = np.frombuffer(png_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def image_dims(png_bytes: bytes) -> tuple[int, int]:
    """Return (width, height) in pixels. Returns (0, 0) on failure."""
    arr = np.frombuffer(png_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0, 0
    h, w = img.shape[:2]
    return w, h


# ─────────────────────────────────────────────────────────────────────────────
# OCR result helpers
# ─────────────────────────────────────────────────────────────────────────────

def words_to_text(words: list[dict]) -> str:
    """Join all OCR word texts into a single space-separated string."""
    return " ".join(w["text"] for w in words)


def conf_stats(words: list[dict]) -> dict:
    """
    Min / mean / max OCR confidence from a word list.
    Returns {"min": None, "mean": None, "max": None} on empty input.
    """
    confs = [w["conf"] for w in words if "conf" in w]
    if not confs:
        return {"min": None, "mean": None, "max": None}
    return {
        "min":  round(min(confs), 3),
        "mean": round(sum(confs) / len(confs), 3),
        "max":  round(max(confs), 3),
    }