"""
aadhaar_masker.py — Production Aadhaar masking engine (v8).

MASKING STRATEGY — ratio-first, one rect per Aadhaar
──────────────────────────────────────────────────────
Every mask is drawn as ONE straight rectangle covering the first 8 digits.
We never draw two separate token rects (which can have a gap between them).
We never guess token boundaries by index alone.

For each source the strategy is:

  word_444 / word_444_multirow
  ────────────────────────────
  Tokens: [D0:4] [D1:4] [D2:4]  — three separate OCR words.
  Strategy: build ONE combined rect spanning left-edge(D0) → right-edge(D1).
  This produces a single seamless black bar over the first 8 digits with no
  gap between the two groups.  D2 (last 4) is never touched.

  NEARNESS GUARD (key fix):
  D0 and D1 must be X-adjacent — the gap between them must be ≤ 1.5×
  the width of D0.  This rejects cases where two 4-digit tokens happen
  to match the value but are far apart on the page (different columns,
  different sections).  If the gap is too large, the hit is SKIPPED.

  word_12_fused
  ─────────────
  Token: [D0:12] — one fused 12-digit OCR word.
  Strategy: mask the left 8/12 width of that token's bounding rect.
  Clean ratio, no adjacency assumptions needed.

  text_444 / text_12_compact  (native PDF text layer)
  ────────────────────────────────────────────────────
  Priority 1: search for the first-8 string directly → mask that rect.
  Priority 2: search for the full-12 string → mask left 8/12 of that rect.
  Priority 3: OCR word fallback using the word_444 combined-rect strategy.

ORIENTED MASKING
────────────────
  Straight text (skew ≤ 4°) → axis-aligned fitz.Rect.
  Angled text   (skew > 4°) → 4-corner filled polygon following the angle.

CONSTRAINTS before any rect is drawn
──────────────────────────────────────
  C1  digits pass _basic_valid()
  C2  hit.status == "UNMASKED" — MASKED hits never touched
  C3  same-row Y check using IDENTICAL formula to aadhaar_patterns._all_same_line
      tol = max(20px, 0.6 × height_of_first_word)
      exception: word_444_multirow
  C4  nearness/X-adjacency check for word_444 tokens
  C5  vertical-token guard — taller than wide → skip
  C6  gate fail → entire occurrence skipped, never partial
"""

from __future__ import annotations

import io
import logging
import math
import re
from typing import Optional

import cv2
import fitz
import numpy as np
from paddleocr import PaddleOCR


logger = logging.getLogger(__name__)
# ─────────────────────────────────────────────────────────────────────────────
# PaddleOCR version detection (supports v2.x and v3.x)
# ─────────────────────────────────────────────────────────────────────────────

def _paddle_major() -> int:
    try:
        import paddleocr
        return int(paddleocr.__version__.split(".")[0])
    except Exception:
        return 2


_PADDLE_V3 = _paddle_major() >= 3



# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

OCR_MIN_CONFIDENCE  = 0.70
RENDER_SCALE        = 2
SHARPNESS_THRESHOLD = 30.0
MASK_PADDING        = 4

# Ratio for word_12_fused and full-12 native search fallback
_RATIO_8_OF_12 = 8.0 / 12.0

# Skew threshold — above this angle, use polygon mask instead of rect
_SKEW_ANGLE_DEG = 4.0

# X-adjacency limit for word_444 token pairs
# Gap between D0 right edge and D1 left edge must be ≤ this × D0 width
_MAX_GAP_FACTOR = 1.5


# ─────────────────────────────────────────────────────────────────────────────
# Digit validity — identical to aadhaar_patterns._basic_valid
# ─────────────────────────────────────────────────────────────────────────────

_BAD_FIRST   = {'0', '1'}
_BAD_NUMBERS = {'123456789012', '000000000000', '999999999999'}


def _basic_valid(digits: str) -> bool:
    if len(digits) != 12 or not digits.isdigit():
        return False
    if digits[0] in _BAD_FIRST:
        return False
    if len(set(digits)) == 1:
        return False
    return digits not in _BAD_NUMBERS


# ─────────────────────────────────────────────────────────────────────────────
# PaddleOCR singleton
# ─────────────────────────────────────────────────────────────────────────────

_ocr_engine: Optional[PaddleOCR] = None


def _get_ocr():
    global _ocr_engine
    if _ocr_engine is None:
        logger.info("Initialising PaddleOCR ...")
        if _PADDLE_V3:
            from paddleocr import PaddleOCR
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
            from paddleocr import PaddleOCR
            _ocr_engine = PaddleOCR(
                use_angle_cls=True, lang="en",
                use_gpu=False, show_log=False,
            )
        logger.info("PaddleOCR ready.")
    return _ocr_engine


# ─────────────────────────────────────────────────────────────────────────────
# Render / OCR
# ─────────────────────────────────────────────────────────────────────────────

def _render_page(page: fitz.Page) -> bytes:
    for scale in [RENDER_SCALE, 1.5, 1.0]:
        mat = fitz.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        png = pix.tobytes("png")
        if len(png) < 5 * 1024 * 1024:
            return png
    return png


def _img_size(png_bytes: bytes) -> tuple[int, int]:
    arr = np.frombuffer(png_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("failed to decode rendered page image")
    h, w = img.shape[:2]
    return w, h


def _sharpness(png_bytes: bytes) -> float:
    arr = np.frombuffer(png_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def _run_ocr(png_bytes: bytes) -> list[dict]:
    """
    Run OCR on a PNG image, returning word dicts compatible with both
    PaddleOCR v2 (list of [polygon, (text, conf)]) and v3 (result object
    with rec_polys / rec_texts / rec_scores keys).
    """
    ocr = _get_ocr()
    arr = np.frombuffer(png_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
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
                    if float(score) >= OCR_MIN_CONFIDENCE:
                        words.append({
                            "text":    str(text).strip(),
                            "conf":    float(score),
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
                if float(conf) >= OCR_MIN_CONFIDENCE:
                    words.append({
                        "text":    str(text).strip(),
                        "conf":    float(conf),
                        "polygon": [tuple(pt) for pt in polygon],
                    })
    except Exception as exc:
        logger.error(f"PaddleOCR error: {exc}")
    return words
    for line in results[0]:
        if line is None:
            continue
        try:
            polygon, (text, conf) = line
            if conf >= OCR_MIN_CONFIDENCE:
                words.append({
                    "text":    text.strip(),
                    "conf":    float(conf),
                    "polygon": [tuple(pt) for pt in polygon],
                })
        except Exception:
            continue
    return words


# ─────────────────────────────────────────────────────────────────────────────
# Coordinate conversion
# ─────────────────────────────────────────────────────────────────────────────

def _to_pdf_points(
    polygon_px: list[tuple],
    img_w: int, img_h: int,
    page_w: float, page_h: float,
) -> list[tuple]:
    sx = page_w / img_w
    sy = page_h / img_h
    return [(px * sx, py * sy) for px, py in polygon_px]


def _rotate_png(png_bytes: bytes, angle: int) -> bytes:
    """Rotate a PNG 90/180/270° clockwise — for rotated-card OCR."""
    arr = np.frombuffer(png_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return png_bytes
    if angle == 90:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        img = cv2.rotate(img, cv2.ROTATE_180)
    elif angle == 270:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else png_bytes


def _unrotate_point(
    x: float, y: float,
    rot_w: int, rot_h: int,
    rotation: int,
) -> tuple[float, float]:
    """
    Map a point from the ROTATED image space back to the ORIGINAL
    (unrotated) image space.

    rot_w, rot_h = dimensions of the rotated image.
    rotation     = the clockwise angle the image was rotated by (90/180/270).

    Inverse of cv2.rotate clockwise:
      90°  CW : original (x', y') = (y, rot_w - 1 - x)
      180°    : original (x', y') = (rot_w - 1 - x, rot_h - 1 - y)
      270° CW : original (x', y') = (rot_h - 1 - y, x)
    """
    if rotation == 90:
        return (y, rot_w - 1 - x)
    if rotation == 180:
        return (rot_w - 1 - x, rot_h - 1 - y)
    if rotation == 270:
        return (rot_h - 1 - y, x)
    return (x, y)   # rotation == 0


def _to_pdf_points_rot(
    polygon_px: list[tuple],
    rot_w: int, rot_h: int,
    page_w: float, page_h: float,
    rotation: int,
) -> list[tuple]:
    """
    Convert an OCR polygon from ROTATED-image pixel space directly to
    ORIGINAL-page PDF-point space.

    Step 1: un-rotate each pixel point back to original-image space.
    Step 2: scale original-image pixels → PDF points.
    Step 3: re-normalize corner order to [tl, tr, br, bl] — un-rotation
            shuffles the corners, and downstream code (skew angle,
            combined-quad masking) needs canonical corner order.
    """
    if rotation in (90, 270):
        orig_w, orig_h = rot_h, rot_w
    else:
        orig_w, orig_h = rot_w, rot_h

    sx = page_w / orig_w
    sy = page_h / orig_h

    pts = []
    for px, py in polygon_px:
        ox, oy = _unrotate_point(px, py, rot_w, rot_h, rotation)
        pts.append((ox * sx, oy * sy))

    return _normalize_corners(pts)


def _normalize_corners(pts: list[tuple]) -> list[tuple]:
    """
    Re-order a 4-point polygon to canonical [top-left, top-right,
    bottom-right, bottom-left].  Needed after un-rotation, which shuffles
    the original corner order.
    """
    if len(pts) != 4:
        return pts
    # top two = smallest y, bottom two = largest y
    s = sorted(pts, key=lambda p: p[1])
    top    = sorted(s[:2], key=lambda p: p[0])   # left, right by x
    bottom = sorted(s[2:], key=lambda p: p[0])
    tl, tr = top[0], top[1]
    bl, br = bottom[0], bottom[1]
    return [tl, tr, br, bl]


# ─────────────────────────────────────────────────────────────────────────────
# Polygon / geometry helpers
# ─────────────────────────────────────────────────────────────────────────────

def _poly_xs(poly: list[tuple]) -> tuple[float, float]:
    """(min_x, max_x) of a polygon."""
    xs = [p[0] for p in poly]
    return min(xs), max(xs)


def _poly_ys(poly: list[tuple]) -> tuple[float, float]:
    """(min_y, max_y) of a polygon."""
    ys = [p[1] for p in poly]
    return min(ys), max(ys)


def _skew_angle(poly: list[tuple]) -> float:
    """Angle (degrees) of the token's top edge relative to horizontal."""
    tl, tr = poly[0], poly[1]
    dx = tr[0] - tl[0]
    dy = tr[1] - tl[1]
    if abs(dx) < 1e-6:
        return 90.0
    return abs(math.degrees(math.atan2(dy, dx)))


def _is_vert(poly: list[tuple]) -> bool:
    """True if the token is taller than wide."""
    bw = max(p[0] for p in poly) - min(p[0] for p in poly)
    bh = max(p[1] for p in poly) - min(p[1] for p in poly)
    return bh > bw * 1.5


def _lerp(a: tuple, b: tuple, t: float) -> tuple:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _pad_quad(pts: list[tuple], pad: float) -> list[tuple]:
    """Expand polygon outward from its centroid by pad pixels."""
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    out = []
    for x, y in pts:
        vx, vy = x - cx, y - cy
        d = math.hypot(vx, vy) or 1.0
        out.append((x + vx / d * pad, y + vy / d * pad))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Drawing helpers — always ONE rect per Aadhaar
# ─────────────────────────────────────────────────────────────────────────────

def _draw_mask_rect(page: fitz.Page, rect: fitz.Rect) -> None:
    page.draw_rect(rect, color=(0, 0, 0), fill=(0, 0, 0))


def _draw_mask_quad(page: fitz.Page, pts: list[tuple]) -> None:
    page.draw_polyline(
        pts + [pts[0]],
        color=(0, 0, 0), fill=(0, 0, 0), width=0, closePath=True,
    )


def _mask_poly_full(page: fitz.Page, poly: list[tuple]) -> str:
    """
    Mask the ENTIRE polygon as one rect (straight) or quad (angled).
    Returns 'rect' or 'quad' for logging.
    """
    angle = _skew_angle(poly)
    if angle <= _SKEW_ANGLE_DEG:
        min_x, max_x = _poly_xs(poly)
        min_y, max_y = _poly_ys(poly)
        r = fitz.Rect(min_x - MASK_PADDING, min_y - MASK_PADDING,
                      max_x + MASK_PADDING, max_y + MASK_PADDING)
        _draw_mask_rect(page, r)
        return f"rect={r}"
    else:
        pts = _pad_quad(poly, MASK_PADDING)
        _draw_mask_quad(page, pts)
        return f"quad(angle={angle:.1f}°)"


def _mask_poly_ratio(page: fitz.Page, poly: list[tuple],
                     ratio: float) -> str:
    """
    Mask the left `ratio` fraction of a polygon.
    Straight → axis-aligned rect of that width.
    Angled   → 4-corner polygon following the text angle.
    Returns description string for logging.
    """
    tl, tr, br, bl = poly[0], poly[1], poly[2], poly[3]
    top_cut = _lerp(tl, tr, ratio)
    bot_cut = _lerp(bl, br, ratio)
    slice_pts = [tl, top_cut, bot_cut, bl]

    angle = _skew_angle(poly)
    if angle <= _SKEW_ANGLE_DEG:
        min_x = min(p[0] for p in slice_pts)
        max_x = max(p[0] for p in slice_pts)
        min_y = min(p[1] for p in slice_pts)
        max_y = max(p[1] for p in slice_pts)
        r = fitz.Rect(min_x - MASK_PADDING, min_y - MASK_PADDING,
                      max_x + MASK_PADDING, max_y + MASK_PADDING)
        _draw_mask_rect(page, r)
        return f"ratio={ratio:.3f} rect={r}"
    else:
        pts = _pad_quad(slice_pts, MASK_PADDING)
        _draw_mask_quad(page, pts)
        return f"ratio={ratio:.3f} quad(angle={angle:.1f}°)"


def _mask_poly_ratio_aware(page: fitz.Page, poly: list[tuple],
                           ratio: float, is_vertical: bool) -> str:
    """
    Rotation-aware ratio mask for a 12-digit fused token.

    Horizontal token (is_vertical=False):
        Mask the LEFT `ratio` fraction — same as _mask_poly_ratio.

    Vertical token (is_vertical=True):
        The card is rotated 90° or 270°.  The 12 digits run top-to-bottom
        in page space, so "first 8 digits" occupies the TOP `ratio` of the
        bounding box's height.  We mask the top fraction instead of the
        left fraction so the correct digits are covered.

    Returns a description string for logging.
    """
    if not is_vertical:
        return _mask_poly_ratio(page, poly, ratio)

    # Vertical case: mask the top `ratio` of the bbox by height.
    # Use a plain axis-aligned rect — angled-polygon logic is not needed
    # because the token is already axis-aligned in page space after
    # coordinate un-rotation by _to_pdf_points_rot.
    min_x, max_x = _poly_xs(poly)
    min_y, max_y = _poly_ys(poly)
    total_h = max_y - min_y
    cut_y   = min_y + total_h * ratio

    r = fitz.Rect(
        min_x - MASK_PADDING, min_y - MASK_PADDING,
        max_x + MASK_PADDING, cut_y  + MASK_PADDING,
    )
    _draw_mask_rect(page, r)
    return f"ratio={ratio:.3f} vertical-rect={r}"


def _mask_combined_rect(page: fitz.Page,
                        poly_a: list[tuple],
                        poly_b: list[tuple]) -> str:
    """
    Mask ONE combined rect spanning left-edge(poly_a) → right-edge(poly_b).
    This covers both D0 and D1 tokens as a single seamless bar with no gap.
    Uses the average Y-envelope of both polygons so the rect is level.
    Straight text only (skew handled by caller).
    """
    min_x = min(_poly_xs(poly_a)[0], _poly_xs(poly_b)[0])
    max_x = max(_poly_xs(poly_a)[1], _poly_xs(poly_b)[1])
    min_y = min(_poly_ys(poly_a)[0], _poly_ys(poly_b)[0])
    max_y = max(_poly_ys(poly_a)[1], _poly_ys(poly_b)[1])
    r = fitz.Rect(min_x - MASK_PADDING, min_y - MASK_PADDING,
                  max_x + MASK_PADDING, max_y + MASK_PADDING)
    _draw_mask_rect(page, r)
    return f"combined_rect={r}"


def _mask_combined_quad(page: fitz.Page,
                        poly_a: list[tuple],
                        poly_b: list[tuple]) -> str:
    """
    Mask ONE combined angled quad spanning poly_a through poly_b.
    Uses tl/bl from poly_a and tr/br from poly_b to follow the text angle.
    """
    tl = poly_a[0]    # top-left of D0
    bl = poly_a[3]    # bottom-left of D0
    tr = poly_b[1]    # top-right of D1
    br = poly_b[2]    # bottom-right of D1
    pts = _pad_quad([tl, tr, br, bl], MASK_PADDING)
    _draw_mask_quad(page, pts)
    angle = _skew_angle(poly_a)
    return f"combined_quad(angle={angle:.1f}°)"


# ─────────────────────────────────────────────────────────────────────────────
# Y-coordinate same-row — IDENTICAL to aadhaar_patterns._all_same_line
# ─────────────────────────────────────────────────────────────────────────────

def _word_height(word: dict) -> float:
    """Identical to aadhaar_patterns._word_height."""
    poly = word.get("polygon")
    if not poly or len(poly) < 2:
        return 30.0
    try:
        ys = [float(pt[1]) for pt in poly]
        h = max(ys) - min(ys)
        return h if h > 5 else 30.0
    except (TypeError, IndexError):
        return 30.0


def _y_centre(word: dict) -> Optional[float]:
    poly = word.get("polygon")
    if not poly or len(poly) < 2:
        return None
    ys = [float(pt[1]) for pt in poly]
    return (min(ys) + max(ys)) / 2.0


def _same_row(words: list[dict]) -> bool:
    """
    Identical formula to aadhaar_patterns._all_same_line:
        tol = max(20.0, 0.6 * _word_height(first_word))
    Ensures the masker never rejects a hit the detector accepted.
    """
    if len(words) <= 1:
        return True
    ys     = [_y_centre(w) for w in words]
    known  = [y for y in ys if y is not None]
    if len(known) < 2:
        return True   # mirrors detector: permissive when data missing
    tol = max(20.0, 0.6 * _word_height(words[0]))
    return (max(known) - min(known)) <= tol


# ─────────────────────────────────────────────────────────────────────────────
# X-adjacency — D0 and D1 must be genuinely next to each other
# ─────────────────────────────────────────────────────────────────────────────

def _x_adjacent(poly_a: list[tuple], poly_b: list[tuple]) -> bool:
    """
    True when poly_b immediately follows poly_a horizontally.
    Gap limit: (left-edge of B) - (right-edge of A) ≤ _MAX_GAP_FACTOR × width(A).
    Rejects cases where two 4-digit tokens match the value but are far
    apart on the page (different columns, address vs Aadhaar, etc).
    Permissive when polygon data is absent (detector already gated on it).
    """
    try:
        a_min_x, a_max_x = _poly_xs(poly_a)
        b_min_x, _       = _poly_xs(poly_b)
        a_width = a_max_x - a_min_x
        if a_width < 1:
            return True
        gap = b_min_x - a_max_x
        return gap <= _MAX_GAP_FACTOR * a_width
    except Exception:
        return True


# ─────────────────────────────────────────────────────────────────────────────
# Token-lookup helpers — return EVERY occurrence
# ─────────────────────────────────────────────────────────────────────────────

_STRIP_NON_DIGIT = re.compile(r'\D')


def _digs(text: str) -> str:
    return _STRIP_NON_DIGIT.sub('', text)


def _find_all_consecutive(words: list[dict],
                           groups: list[str]) -> list[list[dict]]:
    """All non-overlapping adjacent runs matching groups."""
    g       = len(groups)
    n       = len(words)
    matches: list[list[dict]] = []
    i = 0
    while i <= n - g:
        if all(_digs(words[i + k]["text"]) == groups[k] for k in range(g)):
            matches.append(words[i: i + g])
            i += g
        else:
            i += 1
    return matches


def _find_all_single(words: list[dict], digits: str) -> list[dict]:
    return [w for w in words if _digs(w["text"]) == digits]


# ─────────────────────────────────────────────────────────────────────────────
# Result helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ok(digits: str, source: str, n_occ: int) -> dict:
    return {"digits": digits, "source": source,
            "status": "masked", "occurrences": n_occ, "reason": ""}


def _fail(digits: str, source: str, status: str, reason: str) -> dict:
    return {"digits": digits, "source": source,
            "status": status, "occurrences": 0, "reason": reason}


# ─────────────────────────────────────────────────────────────────────────────
# Per-page masking
# ─────────────────────────────────────────────────────────────────────────────

def _redact_aadhaar_page_with_polys(
    page:       fitz.Page,
    hits:       list[dict],
    base_img_w: int,
    base_img_h: int,
    rotation:   int,
) -> list[dict]:
    """
    Mask hits that have word_polys stored from the detection pass.
    Uses the stored polygons directly — no second OCR needed.

    Each hit carries its own img_w/img_h (the rotated image dimensions
    at detection time) which are used for coordinate conversion.
    """
    page_w = page.rect.width
    page_h = page.rect.height
    results = []

    for hit in hits:
        digits     = hit["digits"]
        source     = hit["source"]
        status     = hit.get("status", "")
        word_polys = hit.get("word_polys", [])

        if status != "UNMASKED":
            results.append(_fail(digits, source, "already_masked",
                                 f"hit.status={status!r}"))
            continue

        if not _basic_valid(digits):
            results.append(_fail(digits, source, "invalid", "failed _basic_valid"))
            continue

        if not word_polys:
            results.append(_fail(digits, source, "not_found",
                                 "word_polys empty — no stored polygons"))
            continue

        # Use the img dimensions stored on the hit (from detection time)
        # Fall back to base_img_w/h if not present
        hit_img_w = hit.get("img_w") or base_img_w
        hit_img_h = hit.get("img_h") or base_img_h
        hit_rot   = hit.get("rotation", rotation)

        logger.info(f"      [ATTEMPT] digits={digits} source={source} "
                    f"stored polygons={len(word_polys)} "
                    f"img={hit_img_w}x{hit_img_h} rot={hit_rot}°")

        # Convert stored pixel polygons → PDF-point polygons
        def to_pdf_stored(polygon_px, iw=hit_img_w, ih=hit_img_h, r=hit_rot):
            return _to_pdf_points_rot(polygon_px, iw, ih, page_w, page_h, r)

        # For word_844: polys = [D0:8, D1:4]
        # The entire 8-digit token is the first two Aadhaar groups — mask it fully.
        # D1 (last 4) is never touched.
        if source == "word_844" and len(word_polys) >= 2:
            poly0 = to_pdf_stored(word_polys[0][1])   # 8-digit token
            angle = _skew_angle(poly0)
            if angle <= _SKEW_ANGLE_DEG:
                desc = _mask_poly_full(page, poly0)
            else:
                desc = _mask_poly_full(page, poly0)    # _mask_poly_full handles both
            logger.info(f"      [MASKED] digits={digits} src={source} "
                        f"stored-poly {desc} D1='{word_polys[1][0]}'(untouched)")
            results.append(_ok(digits, source, 1))

        # For word_444 / word_444_multirow: polys = [D0, D1, D2]
        # Mask D0+D1 as combined rect, D2 untouched.
        elif source in ("word_444", "word_444_multirow") and len(word_polys) >= 3:
            poly0 = to_pdf_stored(word_polys[0][1])
            poly1 = to_pdf_stored(word_polys[1][1])
            # No gate checks needed — detector already confirmed these

            angle = _skew_angle(poly0)
            if angle <= _SKEW_ANGLE_DEG:
                desc = _mask_combined_rect(page, poly0, poly1)
            else:
                desc = _mask_combined_quad(page, poly0, poly1)

            logger.info(f"      [MASKED] digits={digits} src={source} "
                        f"stored-poly {desc} D2='{word_polys[2][0]}'(untouched)")
            results.append(_ok(digits, source, 1))

        # For word_12_fused: poly = [D0:12], mask ratio 8/12
        elif source == "word_12_fused" and len(word_polys) >= 1:
            poly0 = to_pdf_stored(word_polys[0][1])
            desc  = _mask_poly_ratio(page, poly0, _RATIO_8_OF_12)
            logger.info(f"      [MASKED] digits={digits} src={source} "
                        f"stored-poly ratio {desc}")
            results.append(_ok(digits, source, 1))

        else:
            # Unexpected poly count — fall back gracefully
            logger.warning(f"      [SKIP] digits={digits} src={source} "
                           f"unexpected word_polys count={len(word_polys)}")
            results.append(_fail(digits, source, "not_found",
                                 f"unexpected word_polys count {len(word_polys)}"))

    return results


def _redact_aadhaar_page(
    page:     fitz.Page,
    words:    list[dict],
    hits:     list[dict],
    img_w:    int,
    img_h:    int,
    rotation: int = 0,
) -> list[dict]:
    page_w = page.rect.width
    page_h = page.rect.height

    def to_pdf(word: dict) -> list[tuple]:
        # img_w/img_h here are the ROTATED image dimensions.
        # _to_pdf_points_rot un-rotates the OCR polygon back to the
        # original page so the mask is drawn correctly on the upright PDF.
        return _to_pdf_points_rot(
            word["polygon"], img_w, img_h, page_w, page_h, rotation
        )

    # ── Gate: same-row + vertical + adjacency ─────────────────────────────
    def gate_basic(words_to_check: list[dict], all_tokens: list[dict],
                   source: str) -> tuple[bool, str]:
        """C3 same-row, C5 vertical."""
        if source != "word_444_multirow":
            if not _same_row(all_tokens):
                centres = [round(_y_centre(w) or 0, 1) for w in all_tokens]
                return False, f"not on same row y_centres={centres}"
        for w in words_to_check:
            if _is_vert(to_pdf(w)):
                return False, f"token '{w['text']}' is vertical"
        return True, ""

    def gate_adjacent(poly_a: list[tuple],
                      poly_b: list[tuple]) -> tuple[bool, str]:
        """C4 X-adjacency between D0 and D1."""
        if not _x_adjacent(poly_a, poly_b):
            a_min, a_max = _poly_xs(poly_a)
            b_min, _     = _poly_xs(poly_b)
            gap = b_min - a_max
            width = a_max - a_min
            return (False,
                    f"D0→D1 gap={gap:.1f} > {_MAX_GAP_FACTOR}×width={width:.1f} "
                    f"— tokens too far apart, not genuine Aadhaar pair")
        return True, ""

    results: list[dict] = []

    for hit in hits:
        digits = hit["digits"]
        source = hit["source"]
        status = hit.get("status", "")

        # C2 — Never touch a MASKED hit
        if status != "UNMASKED":
            logger.info(
                f"      [SKIP] digits={digits} hit.status={status!r} "
                f"— already masked"
            )
            results.append(_fail(digits, source, "already_masked",
                                 f"hit.status={status!r}"))
            continue

        # C1 — Re-validate
        if not _basic_valid(digits):
            logger.warning(f"      [SKIP] digits={digits!r} failed _basic_valid")
            results.append(_fail(digits, source, "invalid",
                                 "failed _basic_valid"))
            continue

        logger.info(f"      [ATTEMPT] digits={digits} source={source}")

        # ══════════════════════════════════════════════════════════════════
        # text_ sources
        # Priority 1: find first-8 string → mask that rect (exact)
        # Priority 2: find full-12 string → mask left 8/12 (ratio)
        # Priority 3: OCR word fallback   → combined rect strategy
        # ══════════════════════════════════════════════════════════════════
        if source.startswith("text_"):
            found = False

            # Priority 1: first-8 direct search
            for needle in [
                f"{digits[:4]} {digits[4:8]}",
                digits[:8],
                f"{digits[:4]}-{digits[4:8]}",
            ]:
                areas = page.search_for(needle)
                if areas:
                    for idx, r in enumerate(areas, 1):
                        r2 = fitz.Rect(
                            r.x0 - MASK_PADDING, r.y0 - MASK_PADDING,
                            r.x1 + MASK_PADDING, r.y1 + MASK_PADDING)
                        _draw_mask_rect(page, r2)
                        logger.info(
                            f"      [MASKED] digits={digits} src={source} "
                            f"occ={idx} native first-8 {needle!r} rect={r2}"
                        )
                    results.append(_ok(digits, source, len(areas)))
                    found = True
                    break

            # Priority 2: full-12 → ratio mask
            if not found:
                for needle in [
                    f"{digits[:4]} {digits[4:8]} {digits[8:]}",
                    digits,
                    f"{digits[:4]}-{digits[4:8]}-{digits[8:]}",
                ]:
                    areas = page.search_for(needle)
                    if areas:
                        for idx, r in enumerate(areas, 1):
                            w12 = r.x1 - r.x0
                            r2  = fitz.Rect(
                                r.x0 - MASK_PADDING,
                                r.y0 - MASK_PADDING,
                                r.x0 + w12 * _RATIO_8_OF_12 + MASK_PADDING,
                                r.y1 + MASK_PADDING)
                            _draw_mask_rect(page, r2)
                            logger.info(
                                f"      [MASKED] digits={digits} src={source} "
                                f"occ={idx} native full-12 {needle!r} "
                                f"ratio={_RATIO_8_OF_12:.3f} rect={r2}"
                            )
                        results.append(_ok(digits, source, len(areas)))
                        found = True
                        break

            # Priority 3: OCR word fallback — 4-4-4 combined rect
            if not found:
                logger.debug(
                    f"      [MASKER] text_ native search failed for "
                    f"{digits!r}; OCR word fallback"
                )
                all_444 = _find_all_consecutive(
                    words, [digits[:4], digits[4:8], digits[8:]])
                if all_444:
                    n_done = 0
                    for idx, m in enumerate(all_444, 1):
                        d0, d1, d2 = m
                        # For text_ sources skip vertical gate — rotated cards
                        # produce vertical polygons in page space but digits are real
                        ok1, r1 = gate_basic([d0, d1], m, source)
                        if not ok1 and "vertical" not in r1:
                            logger.warning(
                                f"      [SKIP] digits={digits} src={source} "
                                f"occ={idx} OCR-444 basic gate: {r1}"
                            )
                            continue
                        poly0 = to_pdf(d0)
                        poly1 = to_pdf(d1)
                        ok2, r2 = gate_adjacent(poly0, poly1)
                        if not ok2:
                            logger.warning(
                                f"      [SKIP] digits={digits} src={source} "
                                f"occ={idx} OCR-444 adj gate: {r2}"
                            )
                            continue
                        angle = _skew_angle(poly0)
                        if angle <= _SKEW_ANGLE_DEG:
                            desc = _mask_combined_rect(page, poly0, poly1)
                        else:
                            desc = _mask_combined_quad(page, poly0, poly1)
                        logger.info(
                            f"      [MASKED] digits={digits} src={source} "
                            f"occ={idx} OCR-444 {desc}"
                        )
                        n_done += 1
                    if n_done:
                        results.append(_ok(digits, source, n_done))
                        found = True

                # OCR 12-fused fallback
                if not found:
                    all_single = _find_all_single(words, digits)
                    if all_single:
                        n_done = 0
                        for idx, w in enumerate(all_single, 1):
                            poly = to_pdf(w)
                            ok1, r1 = gate_basic([w], [w], source)
                            # For text_ sources: allow vertical tokens — rotated
                            # Aadhaar cards produce vertical polygons in page space
                            # after coordinate un-rotation; the digits are real.
                            # Any other gate failure (same-row etc.) still skips.
                            if not ok1 and "vertical" not in r1:
                                logger.warning(
                                    f"      [SKIP] digits={digits} src={source} "
                                    f"occ={idx} OCR-12 gate: {r1}"
                                )
                                continue
                            is_vert = _is_vert(poly)
                            desc = _mask_poly_ratio_aware(
                                page, poly, _RATIO_8_OF_12, is_vert)
                            logger.info(
                                f"      [MASKED] digits={digits} src={source} "
                                f"occ={idx} OCR-12fused {desc}"
                                + (" [vertical/rotated]" if is_vert else "")
                            )
                            n_done += 1
                        if n_done:
                            results.append(_ok(digits, source, n_done))
                            found = True

                if not found:
                    logger.warning(
                        f"      [NOT FOUND] digits={digits} src={source} — "
                        f"all strategies exhausted"
                    )
                    results.append(_fail(digits, source, "not_found",
                                         "all strategies exhausted"))
            continue

        # ══════════════════════════════════════════════════════════════════
        # word_444 / word_444_multirow
        # Combined rect: left-edge(D0) → right-edge(D1), ONE seamless bar.
        # X-adjacency check ensures D0 and D1 are genuinely side by side.
        # ══════════════════════════════════════════════════════════════════
        if source in ("word_444", "word_444_multirow"):
            all_matches = _find_all_consecutive(
                words, [digits[:4], digits[4:8], digits[8:]])
            if not all_matches:
                logger.warning(
                    f"      [NOT FOUND] digits={digits} src={source} — "
                    f"4-4-4 triplet not found in OCR words"
                )
                results.append(_fail(digits, source, "not_found",
                                     "4-4-4 triplet not found"))
                continue

            n_done = 0
            for idx, m in enumerate(all_matches, 1):
                d0, d1, d2 = m

                # C3 same-row + C5 vertical
                ok1, r1 = gate_basic([d0, d1], m, source)
                if not ok1:
                    logger.warning(
                        f"      [SKIP] digits={digits} src={source} "
                        f"occ={idx} basic gate: {r1}"
                    )
                    continue

                poly0 = to_pdf(d0)
                poly1 = to_pdf(d1)

                # C4 X-adjacency — D0 and D1 must be genuinely adjacent
                ok2, r2 = gate_adjacent(poly0, poly1)
                if not ok2:
                    logger.warning(
                        f"      [SKIP] digits={digits} src={source} "
                        f"occ={idx} adjacency gate: {r2}"
                    )
                    continue

                # Draw ONE combined rect/quad for D0+D1
                angle = _skew_angle(poly0)
                if angle <= _SKEW_ANGLE_DEG:
                    desc = _mask_combined_rect(page, poly0, poly1)
                else:
                    desc = _mask_combined_quad(page, poly0, poly1)

                logger.info(
                    f"      [MASKED] digits={digits} src={source} "
                    f"occ={idx} {desc} D2='{d2['text']}'(untouched)"
                )
                n_done += 1

            if n_done:
                results.append(_ok(digits, source, n_done))
            else:
                results.append(_fail(digits, source, "skipped",
                                     "all occurrences failed gate checks"))
            continue

        # ══════════════════════════════════════════════════════════════════
        # word_844 — mask the entire 8-digit token (first two groups)
        # The 4-digit last-4 token is never touched.
        # ══════════════════════════════════════════════════════════════════
        if source == "word_844":
            # Search for the 8-digit prefix token
            all_eight = _find_all_single(words, digits[:8])
            if not all_eight:
                logger.warning(
                    f"      [NOT FOUND] digits={digits} src={source} — "
                    f"8-digit token not found"
                )
                results.append(_fail(digits, source, "not_found",
                                     "8-digit token not found"))
                continue

            n_done = 0
            for idx, w in enumerate(all_eight, 1):
                poly = to_pdf(w)
                ok1, r1 = gate_basic([w], [w], source)
                if not ok1 and "vertical" not in r1:
                    logger.warning(
                        f"      [SKIP] digits={digits} src={source} "
                        f"occ={idx} gate: {r1}"
                    )
                    continue
                desc = _mask_poly_full(page, poly)
                logger.info(
                    f"      [MASKED] digits={digits} src={source} "
                    f"occ={idx} full-8 {desc}"
                )
                n_done += 1

            if n_done:
                results.append(_ok(digits, source, n_done))
            else:
                results.append(_fail(digits, source, "skipped",
                                     "all occurrences failed gate checks"))
            continue

        # ══════════════════════════════════════════════════════════════════
        # word_12_fused — ratio mask 8/12 of the single token
        # ══════════════════════════════════════════════════════════════════
        if source == "word_12_fused":
            all_single = _find_all_single(words, digits)
            if not all_single:
                logger.warning(
                    f"      [NOT FOUND] digits={digits} src={source} — "
                    f"12-digit token not found"
                )
                results.append(_fail(digits, source, "not_found",
                                     "12-digit token not found"))
                continue

            n_done = 0
            for idx, w in enumerate(all_single, 1):
                poly = to_pdf(w)
                ok1, r1 = gate_basic([w], [w], source)
                if not ok1:
                    logger.warning(
                        f"      [SKIP] digits={digits} src={source} "
                        f"occ={idx} gate: {r1}"
                    )
                    continue
                desc = _mask_poly_ratio(page, poly, _RATIO_8_OF_12)
                logger.info(
                    f"      [MASKED] digits={digits} src={source} "
                    f"occ={idx} {desc}"
                )
                n_done += 1

            if n_done:
                results.append(_ok(digits, source, n_done))
            else:
                results.append(_fail(digits, source, "skipped",
                                     "all occurrences failed gate checks"))
            continue

        # ══════════════════════════════════════════════════════════════════
        # Fallback — unknown source, try 4-4-4 combined then 12-fused ratio
        # ══════════════════════════════════════════════════════════════════
        logger.debug(
            f"      [MASKER] unknown source={source!r}; "
            f"trying 4-4-4 combined then 12-fused ratio"
        )
        resolved = False

        all_444 = _find_all_consecutive(
            words, [digits[:4], digits[4:8], digits[8:]])
        if all_444:
            n_done = 0
            for idx, m in enumerate(all_444, 1):
                d0, d1, d2 = m
                ok1, r1 = gate_basic([d0, d1], m, source)
                if not ok1:
                    logger.warning(
                        f"      [SKIP] digits={digits} fallback-444 "
                        f"occ={idx} gate: {r1}"
                    )
                    continue
                poly0, poly1 = to_pdf(d0), to_pdf(d1)
                ok2, r2 = gate_adjacent(poly0, poly1)
                if not ok2:
                    logger.warning(
                        f"      [SKIP] digits={digits} fallback-444 "
                        f"occ={idx} adj gate: {r2}"
                    )
                    continue
                angle = _skew_angle(poly0)
                if angle <= _SKEW_ANGLE_DEG:
                    desc = _mask_combined_rect(page, poly0, poly1)
                else:
                    desc = _mask_combined_quad(page, poly0, poly1)
                logger.info(
                    f"      [MASKED] digits={digits} fallback-444 "
                    f"occ={idx} {desc}"
                )
                n_done += 1
            if n_done:
                results.append(_ok(digits, source, n_done))
                resolved = True

        if not resolved:
            all_single = _find_all_single(words, digits)
            if all_single:
                n_done = 0
                for idx, w in enumerate(all_single, 1):
                    poly = to_pdf(w)
                    ok1, r1 = gate_basic([w], [w], source)
                    # Allow vertical tokens — rotated cards produce vertical
                    # polygons in page space; skip only non-vertical gate failures.
                    if not ok1 and "vertical" not in r1:
                        logger.warning(
                            f"      [SKIP] digits={digits} fallback-12 "
                            f"occ={idx} gate: {r1}"
                        )
                        continue
                    is_vert = _is_vert(poly)
                    desc = _mask_poly_ratio_aware(
                        page, poly, _RATIO_8_OF_12, is_vert)
                    logger.info(
                        f"      [MASKED] digits={digits} fallback-12 "
                        f"occ={idx} {desc}"
                        + (" [vertical/rotated]" if is_vert else "")
                    )
                    n_done += 1
                if n_done:
                    results.append(_ok(digits, source, n_done))
                    resolved = True

        if not resolved:
            logger.warning(
                f"      [NOT FOUND] digits={digits} src={source} — "
                f"all fallback strategies exhausted"
            )
            results.append(_fail(digits, source, "not_found",
                                 "all fallback strategies exhausted"))

    return results


# ─────────────────────────────────────────────────────────────────────────────
# AadhaarMasker — public class
# ─────────────────────────────────────────────────────────────────────────────

class AadhaarMasker:
    """
    Masks every UNMASKED Aadhaar hit → first 8 digits covered, last 4 visible.
    Uses one seamless rect per Aadhaar — no gaps, no false positives.
    """

    def __init__(self, s3):
        self.s3 = s3
        _get_ocr()

    def mask(self, detection_result: dict, dry_run: bool = False) -> dict:
        key           = detection_result["key"]
        det_status    = detection_result.get("status", "")
        unmasked_hits = detection_result.get("unmasked_hits", [])

        if det_status != "UNMASKED" or not unmasked_hits:
            logger.info(f"[MASKER] {key} — nothing to mask")
            return {"key": key, "status": "compliant",
                    "masked_count": 0, "skipped": [],
                    "org_key": "", "error": ""}

        logger.info(f"[MASKER] {key} — {len(unmasked_hits)} UNMASKED hit(s)")

        try:
            pdf_bytes = self.s3.download(key)
            doc       = fitz.open(stream=pdf_bytes, filetype="pdf")
            try:
                return self._mask_doc(key, pdf_bytes, doc, unmasked_hits, dry_run)
            finally:
                doc.close()
        except Exception as exc:
            logger.error(f"[MASKER] {key} fatal: {exc}", exc_info=True)
            return {"key": key, "status": "error",
                    "masked_count": 0, "skipped": [],
                    "org_key": "", "error": str(exc)}

    def _mask_doc(self, key, pdf_bytes, doc, unmasked_hits, dry_run):
        # Group hits by (page, rotation) — each group is OCR'd once at its
        # own orientation.  Rotated Aadhaar cards (rotation 90/180/270) are
        # rendered rotated so OCR can read them; the resulting mask
        # coordinates are mapped back to the original page space.
        hits_by_pr: dict[tuple, list[dict]] = {}
        for h in unmasked_hits:
            pr_key = (h["page"], h.get("rotation", 0))
            hits_by_pr.setdefault(pr_key, []).append(h)

        total_masked = 0
        all_skipped: list[str] = []
        any_drawn   = False

        for (page_num, rotation), page_hits in sorted(hits_by_pr.items()):
            page_idx = page_num - 1
            if page_idx < 0 or page_idx >= len(doc):
                logger.warning(f"[MASKER] {key} p{page_num} — out of range")
                all_skipped.extend(h["digits"] for h in page_hits)
                continue

            page = doc[page_idx]
            logger.info(
                f"[MASKER] {key} page {page_num}/{len(doc)} "
                f"rotation={rotation}° — {len(page_hits)} hit(s)"
            )

            try:
                base_png = _render_page(page)
                # OCR is done on the rotated image so digits read correctly
                ocr_png  = (_rotate_png(base_png, rotation)
                            if rotation else base_png)
                img_w, img_h = _img_size(ocr_png)
            except Exception as exc:
                logger.error(f"[MASKER] {key} p{page_num} render failed: {exc}")
                all_skipped.extend(h["digits"] for h in page_hits)
                continue

            sharp = _sharpness(ocr_png)
            logger.info(f"[MASKER] {key} p{page_num} sharpness={sharp:.1f}")
            if sharp < SHARPNESS_THRESHOLD:
                logger.warning(
                    f"[MASKER] {key} p{page_num} — sharpness {sharp:.1f} "
                    f"< {SHARPNESS_THRESHOLD} — skipping page"
                )
                all_skipped.extend(h["digits"] for h in page_hits)
                continue

            if dry_run:
                logger.info(
                    f"[MASKER] {key} p{page_num} rotation={rotation}° — "
                    f"DRY RUN: would process {len(page_hits)} hit(s)"
                )
                total_masked += len(page_hits)
                continue

            # Use stored word polygons from detector when available.
            # This avoids a second independent OCR pass (which can produce
            # different results) and is critical for rotated cards.
            hits_with_polys    = [h for h in page_hits if h.get("word_polys")]
            hits_without_polys = [h for h in page_hits if not h.get("word_polys")]

            all_page_results = []

            # Hits that already have polygons from the detection pass
            if hits_with_polys:
                logger.info(
                    f"[MASKER] {key} p{page_num} — "
                    f"{len(hits_with_polys)} hit(s) using stored polygons"
                )
                all_page_results += _redact_aadhaar_page_with_polys(
                    page=page, hits=hits_with_polys,
                    base_img_w=img_w, base_img_h=img_h, rotation=rotation,
                )

            # Hits that need re-OCR (text_ sources, no stored poly)
            if hits_without_polys:
                words = _run_ocr(ocr_png)
                logger.info(
                    f"[MASKER] {key} p{page_num} rotation={rotation}° — "
                    f"{len(words)} OCR word(s) for {len(hits_without_polys)} hit(s)"
                )
                all_page_results += _redact_aadhaar_page(
                    page=page, words=words, hits=hits_without_polys,
                    img_w=img_w, img_h=img_h, rotation=rotation,
                )
            
            page_results = all_page_results

            for pr in page_results:
                st = pr["status"]
                if st == "masked":
                    total_masked += pr.get("occurrences", 1)
                    any_drawn     = True
                elif st == "already_masked":
                    pass
                else:
                    all_skipped.append(pr["digits"])

        # ── Upload ────────────────────────────────────────────────────────
        org_key = ""
        status  = "compliant"

        if dry_run:
            status = "masked_dry_run" if total_masked > 0 else "compliant"
            logger.info(
                f"[MASKER] {key} DRY RUN — "
                f"would mask {total_masked} occurrence(s)"
            )
        elif any_drawn:
            org_key = self.s3.upload_as_org(key, pdf_bytes)
            out = io.BytesIO()
            doc.save(out, deflate=True, garbage=4)
            self.s3.upload(key, out.getvalue())
            if all_skipped:
                status = "partial"
                logger.warning(
                    f"[MASKER] {key} PARTIAL — "
                    f"masked={total_masked} skipped={all_skipped}"
                )
            else:
                status = "masked"
                logger.info(
                    f"[MASKER] {key} MASKED — "
                    f"{total_masked} occurrence(s) | backup={org_key}"
                )
        elif all_skipped:
            status = "error"
            logger.error(
                f"[MASKER] {key} ERROR — 0 masked, skipped={all_skipped}"
            )

        return {
            "key":          key,
            "status":       status,
            "masked_count": total_masked,
            "skipped":      all_skipped,
            "org_key":      org_key,
            "error":        (
                f"{len(all_skipped)} hit(s) could not be masked: {all_skipped}"
                if all_skipped else ""
            ),
        }