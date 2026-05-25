"""
pipeline.py — Aadhaar detection and masking pipeline for the API.

Mirrors the original production S3 pipeline exactly — same detection
engine (aadhaar_patterns.py), same masker (aadhaar_masker.py) — but
operates on raw PDF bytes instead of S3 keys via _MemoryS3 adapter.

The ONLY bug fixed from the original:
  STEP 1 (word-level VID detection) used _all_same_line with tolerance
  max(20px, 0.6 × height). On Aadhaar cards the Aadhaar number line and
  VID line are ~20-22px apart, causing '4551 7031 6832 9115' to be
  treated as a VID and '455170316832' poisoned. Fixed in aadhaar_patterns.py
  by replacing that single check with _vid_strict_same_line (max 8px,
  0.25 × height) — everything else in the engine is untouched.

Public API
──────────
  process_pdf(pdf_bytes, filename) → (status_dict, masked_pdf_bytes | None)
"""

from __future__ import annotations

import logging
from typing import Optional

import fitz

import ocr_engine as _ocr

logger = logging.getLogger(__name__)

_SHARPNESS_THRESHOLD: float = 5.0


# ─────────────────────────────────────────────────────────────────────────────
# _MemoryS3 — drop-in S3Handler for in-memory masking
# ─────────────────────────────────────────────────────────────────────────────

class _MemoryS3:
    """
    Satisfies the S3Handler interface without touching AWS.

    AadhaarMasker calls:
        download(key)            → returns pre-loaded pdf_bytes
        upload_as_org(key, data) → logs, discards (no backup needed in API)
        upload(key, data)        → captures masked PDF bytes
        exists(key)              → always False
    """
    def __init__(self, pdf_bytes: bytes) -> None:
        self._pdf       = pdf_bytes
        self.masked_bytes: Optional[bytes] = None
        self.org_key    = ""

    def download(self, key: str) -> bytes:
        return self._pdf

    def upload_as_org(self, key: str, original_bytes: bytes) -> str:
        stem = key[:-4] if key.lower().endswith(".pdf") else key
        self.org_key = stem + "_org.pdf"
        logger.info("[MEM-S3] upload_as_org suppressed (key: %s)", self.org_key)
        return self.org_key

    def upload(self, key: str, data: bytes) -> None:
        self.masked_bytes = data
        logger.info("[MEM-S3] Masked PDF captured — %d bytes", len(data))

    def exists(self, key: str) -> bool:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Detection — mirrors AadhaarProcessor._process_doc() without S3
# ─────────────────────────────────────────────────────────────────────────────

def _detect(pdf_bytes: bytes, filename: str) -> dict:
    """
    Run aadhaar_patterns.detect_aadhaar_on_page() on every page.
    Multi-orientation OCR (0°/90°/180°/270°), shared page_seen set.
    Returns same result dict shape as AadhaarProcessor.process().
    """
    from aadhaar_patterns import detect_aadhaar_on_page
    import re as _re

    _STRIP = _re.compile(r'\D')

    def _strip(t): return _STRIP.sub('', t)

    def _find_polys(digits, source, words):
        if source.startswith("text_"):
            return []
        pw = [w for w in words if len(w.get("polygon", [])) == 4]
        if source == "word_12_fused":
            for w in pw:
                if _strip(w["text"]) == digits:
                    return [(w["text"], w["polygon"])]
        elif source == "word_844":
            d8, d4 = digits[:8], digits[8:]
            for i in range(len(pw) - 1):
                if _strip(pw[i]["text"]) == d8 and _strip(pw[i+1]["text"]) == d4:
                    return [(pw[i]["text"], pw[i]["polygon"]),
                            (pw[i+1]["text"], pw[i+1]["polygon"])]
        elif source in ("word_444", "word_444_multirow"):
            g = [digits[:4], digits[4:8], digits[8:]]
            for i in range(len(pw) - 2):
                if all(_strip(pw[i+k]["text"]) == g[k] for k in range(3)):
                    return [(pw[i+k]["text"], pw[i+k]["polygon"]) for k in range(3)]
        return []

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        return {"key": filename, "status": "error",
                "unmasked_count": 0, "masked_count": 0,
                "unmasked_hits": [], "masked_hits": [],
                "page_logs": [], "total_pages": 0, "error": str(exc)}

    all_unmasked, all_masked, page_logs = [], [], []

    try:
        for pn in range(len(doc)):
            page     = doc[pn]
            page_num = pn + 1
            plog     = {
                "page": page_num, "rotation_status": None,
                "quality_score": None, "ocr_words": 0,
                "aadhaar_status": None, "min_conf": None,
                "mean_conf": None, "max_conf": None, "notes": "",
            }

            try:
                base_png = _ocr.render_page(page)
            except Exception as exc:
                plog["notes"] = f"Render failed: {exc}"
                page_logs.append(plog)
                continue

            sharp = _ocr.sharpness(base_png)
            plog["quality_score"] = round(sharp, 2)
            if sharp < _SHARPNESS_THRESHOLD:
                plog["rotation_status"] = "REJECTED"
                plog["notes"] = f"Sharpness {sharp:.1f} < {_SHARPNESS_THRESHOLD}"
                page_logs.append(plog)
                continue

            page_seen: set = set()
            best_rot, best_hits, best_words, best_wc = 0, [], [], 0

            for rot in (0, 90, 180, 270):
                rot_png   = _ocr.rotate_png(base_png, rot) if rot else base_png
                rot_words = _ocr.run_ocr(rot_png)
                full_text = _ocr.words_to_text(rot_words)
                hits      = detect_aadhaar_on_page(
                    rot_words, full_text, page_num, seen=page_seen
                )
                has_hit = any(h.status in ("UNMASKED", "MASKED") for h in hits)
                logger.info(
                    "[DETECT] Page %d rot=%d° words=%d hits=%d aadhaar=%s",
                    page_num, rot, len(rot_words), len(hits), has_hit,
                )
                if has_hit:
                    best_rot, best_hits, best_words, best_wc = (
                        rot, hits, rot_words, len(rot_words)
                    )
                    break
                if len(rot_words) > best_wc:
                    best_rot, best_hits, best_words, best_wc = (
                        rot, hits, rot_words, len(rot_words)
                    )

            win_png      = _ocr.rotate_png(base_png, best_rot) if best_rot else base_png
            img_w, img_h = _ocr.image_dims(win_png)
            cstats       = _ocr.conf_stats(best_words)

            plog.update({
                "rotation_status": "PASS" if best_rot == 0 else f"ROTATED_{best_rot}",
                "ocr_words": best_wc,
                "min_conf":  cstats["min"],
                "mean_conf": cstats["mean"],
                "max_conf":  cstats["max"],
            })

            page_unmasked = [h for h in best_hits if h.status == "UNMASKED"]
            page_masked   = [h for h in best_hits if h.status == "MASKED"]
            plog["aadhaar_status"] = (
                "UNMASKED" if page_unmasked else
                ("MASKED" if page_masked else "NONE")
            )

            for h in page_unmasked:
                all_unmasked.append({
                    "page": h.page, "status": h.status,
                    "raw": h.raw, "digits": h.digits,
                    "source": h.source, "confidence": h.confidence,
                    "rotation": best_rot,
                    "word_polys": _find_polys(h.digits, h.source, best_words),
                    "img_w": img_w, "img_h": img_h,
                })
            for h in page_masked:
                all_masked.append({
                    "page": h.page, "digits": h.digits,
                    "source": h.source, "rotation": best_rot,
                })

            page_logs.append(plog)

    finally:
        doc.close()

    status = "UNMASKED" if all_unmasked else "MASKED"
    logger.info(
        "[DETECT] '%s' status=%s unmasked=%d masked=%d",
        filename, status, len(all_unmasked), len(all_masked),
    )
    return {
        "key": filename, "status": status,
        "unmasked_count": len(all_unmasked),
        "masked_count":   len(all_masked),
        "unmasked_hits":  all_unmasked,
        "masked_hits":    all_masked,
        "page_logs":      page_logs,
        "total_pages":    len(page_logs),
        "error":          "",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Masking — AadhaarMasker via _MemoryS3
# ─────────────────────────────────────────────────────────────────────────────

def _mask(pdf_bytes: bytes, det: dict) -> tuple[dict, Optional[bytes]]:
    from aadhaar_masker import AadhaarMasker

    if det["status"] != "UNMASKED" or not det["unmasked_hits"]:
        return ({"status": "compliant", "masked_count": 0,
                 "skipped": [], "org_key": "", "error": ""}, None)

    mem = _MemoryS3(pdf_bytes)
    try:
        result = AadhaarMasker(s3=mem).mask(det, dry_run=False)
    except Exception as exc:
        logger.error("[MASKER] Fatal: %s", exc, exc_info=True)
        return ({"status": "error", "masked_count": 0,
                 "skipped": [h["digits"] for h in det["unmasked_hits"]],
                 "org_key": "", "error": str(exc)}, None)

    logger.info(
        "[MASKER] status=%s masked=%d skipped=%d",
        result.get("status"), result.get("masked_count", 0),
        len(result.get("skipped", [])),
    )
    return result, mem.masked_bytes


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def process_pdf(
    pdf_bytes: bytes,
    filename:  str = "document.pdf",
) -> tuple[dict, Optional[bytes]]:
    """
    Detect and mask all UNMASKED Aadhaar numbers in a PDF.

    Returns (status_dict, masked_pdf_bytes | None).
    masked_pdf_bytes is None when the document was already compliant.

    status_dict keys:
      detection_status  : "UNMASKED" | "MASKED" | "error"
      unmasked_count    : int
      processing_time_s : float
      notes             : str
    """
    import time
    t0 = time.monotonic()

    det = _detect(pdf_bytes, filename)

    if det["status"] == "error":
        return ({"detection_status": "error", "unmasked_count": 0,
                 "processing_time_s": round(time.monotonic() - t0, 2),
                 "notes": det.get("error", "")}, None)

    mask_result, masked_bytes = _mask(pdf_bytes, det)

    elapsed = round(time.monotonic() - t0, 2)
    notes   = []
    if mask_result.get("error"):
        notes.append(f"mask: {mask_result['error']}")
    if mask_result.get("skipped"):
        notes.append(f"skipped: {mask_result['skipped']}")

    return (
        {
            "detection_status": det["status"],
            "unmasked_count":   det["unmasked_count"],
            "processing_time_s": elapsed,
            "notes":            " | ".join(notes),
        },
        masked_bytes,
    )