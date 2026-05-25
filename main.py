"""
main.py — Entry point for the Aadhaar Masking API.

Sets up logging (console + rotating file) then starts uvicorn.

Log file
────────
  Written to ./logs/aadhaar_api_YYYYMMDD_HHMMSS.log
  10 MB per file, 5 rotated backups kept.
  All modules write to the same handlers via the root logger.
  PaddleOCR internal logs (ppocr / ppdet / paddle) are silenced.

Run
───
  python main.py

  OR directly with uvicorn (--workers 1 is required):
  uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1

Project layout (all files in the same folder)
──────────────────────────────────────────────
  main.py              ← this file (entry point + logging setup)
  app.py               ← FastAPI app + all routes + Pydantic schemas
  pipeline.py          ← process_pdf() — OCR detect + pixel mask + PDF rebuild
  ocr_engine.py        ← PaddleOCR singleton + image helpers
  aadhaar_masker.py    ← production masker (s3_handler import removed)
  aadhaar_patterns.py  ← production pattern engine (unchanged)
  logs/                ← created automatically on first run

Dependencies
────────────
  pip install fastapi "uvicorn[standard]" python-multipart
  (paddleocr, pymupdf, opencv-python-headless, numpy already installed)
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────────
# Logging — configured BEFORE any other import so all modules inherit it
# ─────────────────────────────────────────────────────────────────────────────

_LOG_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(_LOG_DIR, exist_ok=True)

_TS       = datetime.now().strftime("%Y%m%d_%H%M%S")
_LOG_FILE = os.path.join(_LOG_DIR, f"aadhaar_api_{_TS}.log")

_FMT  = "%(asctime)s [%(levelname)-8s] %(name)s — %(message)s"
_DATE = "%Y-%m-%d %H:%M:%S"


class _FlushStreamHandler(logging.StreamHandler):
    """Flushes stdout after every log record — real-time console output."""
    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


class _FlushFileHandler(logging.handlers.RotatingFileHandler):
    """Flushes the log file after every record + rotates at 10 MB."""
    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


def _configure_logging() -> None:
    # Force UTF-8 line-buffered output on Windows
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)

    formatter = logging.Formatter(_FMT, _DATE)

    console = _FlushStreamHandler(sys.stdout)
    console.setFormatter(formatter)

    logfile = _FlushFileHandler(
        _LOG_FILE,
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5,
        encoding="utf-8",
    )
    logfile.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(console)
    root.addHandler(logfile)

    # Silence PaddleOCR's internal verbose output
    for _noisy in ("ppocr", "ppdet", "paddle", "paddleocr", "paddlex"):
        logging.getLogger(_noisy).setLevel(logging.ERROR)


_configure_logging()

logger = logging.getLogger(__name__)
logger.info("[MAIN] Log file: %s", _LOG_FILE)

# ─────────────────────────────────────────────────────────────────────────────
# Import app AFTER logging is configured
# ─────────────────────────────────────────────────────────────────────────────

from app import app  # noqa: F401 — re-exported for `uvicorn main:app`


# ─────────────────────────────────────────────────────────────────────────────
# Dev runner  (python main.py)
# ─────────────────────────────────────────────────────────────────────────────

def _main() -> None:
    import uvicorn

    logger.info("[MAIN] Starting uvicorn on 0.0.0.0:8000 …")
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        workers=1,     # MUST be 1 — PaddleOCR singleton is not thread-safe
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    _main()