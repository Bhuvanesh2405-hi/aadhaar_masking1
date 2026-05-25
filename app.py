"""
app.py — FastAPI application, Pydantic schemas, and all routes.

Endpoints
─────────
  GET  /health         liveness + OCR readiness check
  POST /mask/upload    multipart PDF upload  → masked PDF file download
  POST /mask/base64    base64 JSON body      → masked PDF as base64 string

Pipeline (both endpoints):
  1. Validate PDF bytes (magic bytes + 50 MB size guard)
  2. pipeline.process_pdf() — OCR + regex detect + pixel mask + rebuild PDF
  3. Return masked PDF directly (upload) or as base64 (base64 endpoint)

Heavy OCR work is synchronous — run_in_executor() offloads to thread pool
so the async event loop is never blocked during OCR.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from contextlib import asynccontextmanager
from functools import partial
from typing import Optional

from fastapi                 import FastAPI, File, HTTPException, UploadFile, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses       import JSONResponse, Response
from pydantic                import BaseModel, Field

import ocr_engine as _engine
from pipeline import process_pdf as _process_pdf

logger = logging.getLogger(__name__)

_MAX_FILE_BYTES = 50 * 1024 * 1024   # 50 MB hard limit
_PDF_MAGIC      = b"%PDF"


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic schemas
# ─────────────────────────────────────────────────────────────────────────────

class Base64Request(BaseModel):
    """JSON body for POST /mask/base64."""
    pdf_base64: str           = Field(
        ...,
        description="Standard base64-encoded PDF — no data-URI prefix needed.",
    )
    filename:   Optional[str] = Field(
        "document.pdf",
        description="Original filename — echoed back in the response.",
    )
    dry_run:    bool          = Field(
        False,
        description="Detect only — skip masking. masked_pdf_base64 will be null.",
    )


class HealthResponse(BaseModel):
    status:         str  = Field(..., description="'ok' when the service is running.")
    ocr_ready:      bool = Field(..., description="True once PaddleOCR is initialised.")
    paddle_version: str  = Field(..., description="Installed paddleocr version.")


# ─────────────────────────────────────────────────────────────────────────────
# Lifespan — warm up PaddleOCR at startup
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def _lifespan(app: FastAPI):
    logger.info("[STARTUP] Aadhaar Masking API — warming up PaddleOCR …")
    _engine.warmup()
    logger.info("[STARTUP] Ready — accepting requests.")
    yield
    logger.info("[SHUTDOWN] API stopped.")


# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Aadhaar Masking API",
    description=(
        "Detect and mask Aadhaar numbers in PDF documents.\n\n"
        "Uses PaddleOCR v3 (`PP-OCRv5_mobile_det` / `en_PP-OCRv5_mobile_rec` / "
        "`PP-LCNet_x1_0_textline_ori`) with simple regex-based detection.\n\n"
        "Masking draws a black rectangle over the first 8 digits directly on "
        "the page image — masks are baked in and cannot be removed by selecting text."
    ),
    version="2.0.0",
    lifespan=_lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def _unhandled_error(request: Request, exc: Exception) -> JSONResponse:
    logger.critical(
        "[EXCEPTION] %s %s — %s", request.method, request.url.path, exc, exc_info=True,
    )
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {exc}"},
    )


# ─────────────────────────────────────────────────────────────────────────────
# Core pipeline runner  (sync — runs in thread pool)
# ─────────────────────────────────────────────────────────────────────────────

def _run_pipeline(
    pdf_bytes: bytes,
    filename:  str,
    dry_run:   bool,
) -> tuple[dict, Optional[bytes]]:
    """
    Validate → detect → mask.
    Returns (status_dict, masked_pdf_bytes | None).
    """
    if not pdf_bytes.startswith(_PDF_MAGIC):
        raise HTTPException(
            status_code=422,
            detail="File does not appear to be a valid PDF (missing %PDF header).",
        )

    logger.info(
        "[PIPELINE] '%s' — %.1f KB  dry_run=%s",
        filename, len(pdf_bytes) / 1024, dry_run,
    )

    if dry_run:
        return (
            {"detection_status": "dry_run", "unmasked_count": 0,
             "processing_time_s": 0.0, "notes": "dry_run — no masking performed"},
            None,
        )

    return _process_pdf(pdf_bytes, filename)


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
async def health() -> HealthResponse:
    """
    Liveness + OCR readiness check.
    `ocr_ready` becomes true after the first warmup call at startup.
    """
    return HealthResponse(
        status="ok",
        ocr_ready=_engine.is_ready(),
        paddle_version=_engine.paddle_version(),
    )


@app.post(
    "/mask/upload",
    summary="Upload a PDF — returns masked PDF file",
    tags=["Masking"],
)
async def mask_upload(
    file:    UploadFile = File(..., description="PDF file to process."),
    dry_run: bool       = False,
):
    """
    Upload a PDF via **multipart/form-data**.

    **Responses:**
    - Aadhaar found and masked → **downloads the masked PDF directly** (`application/pdf`).
    - Already compliant (no unmasked Aadhaar) → JSON `{"status": "MASKED", ...}`.
    - Error → JSON `{"status": "error", ...}`.

    Add `?dry_run=true` to detect only without drawing any masks.
    """
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Only .pdf files are accepted.")

    pdf_bytes = await file.read()
    if len(pdf_bytes) > _MAX_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {_MAX_FILE_BYTES // (1024 * 1024)} MB limit.",
        )

    loop = asyncio.get_event_loop()
    status, masked_bytes = await loop.run_in_executor(
        None,
        partial(_run_pipeline, pdf_bytes, file.filename or "upload.pdf", dry_run),
    )

    # Aadhaar was found and masked — return the PDF file directly
    if masked_bytes:
        out_name = (file.filename or "masked.pdf").replace(".pdf", "_masked.pdf")
        return Response(
            content=masked_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
        )

    # Already compliant or dry-run — return JSON summary
    return JSONResponse(content={
        "status":          status.get("detection_status", "MASKED"),
        "unmasked_count":  status.get("unmasked_count", 0),
        "processing_time": status.get("processing_time_s", 0),
        "notes":           status.get("notes", ""),
    })


@app.post(
    "/mask/base64",
    summary="Submit base64 PDF — returns masked base64",
    tags=["Masking"],
)
async def mask_base64(body: Base64Request):
    """
    Submit a **base64-encoded PDF** in a JSON body.

    Preferred for backend-to-backend calls where multipart upload is inconvenient.

    **Response JSON:**
    ```json
    {
      "status":            "UNMASKED",
      "unmasked_count":    2,
      "masked_pdf_base64": "<base64 string>",
      "processing_time":   14.3,
      "notes":             ""
    }
    ```
    - `masked_pdf_base64` is `null` when the document was already compliant.
    - Decode the base64 string to get the masked PDF bytes.
    """
    try:
        pdf_bytes = base64.b64decode(body.pdf_base64)
    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Invalid base64 data in pdf_base64 field.",
        )

    if len(pdf_bytes) > _MAX_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Decoded PDF exceeds {_MAX_FILE_BYTES // (1024 * 1024)} MB limit.",
        )

    loop = asyncio.get_event_loop()
    status, masked_bytes = await loop.run_in_executor(
        None,
        partial(
            _run_pipeline,
            pdf_bytes,
            body.filename or "document.pdf",
            body.dry_run,
        ),
    )

    return JSONResponse(content={
        "status":            status.get("detection_status", "MASKED"),
        "unmasked_count":    status.get("unmasked_count", 0),
        "masked_pdf_base64": base64.b64encode(masked_bytes).decode()
                             if masked_bytes else None,
        "processing_time":   status.get("processing_time_s", 0),
        "notes":             status.get("notes", ""),
    })