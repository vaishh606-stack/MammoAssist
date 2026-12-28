from __future__ import annotations

import os
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from mammoassist.model_runtime import ModelNotReady, ResearchOnnxRuntime
from mammoassist.preprocessing import VIEWS, decode_image_bytes

app = FastAPI(
    title="MammoAssist Research Inference API",
    version="0.2.0",
    description=(
        "Research-only four-view image ingestion and model-output service. "
        "Not for clinical use; no diagnosis or calibrated clinical risk is returned."
    ),
)

allowed_origins = [x.strip() for x in os.getenv("API_CORS_ORIGINS", "http://localhost:8501").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

runtime = ResearchOnnxRuntime()
MAX_FILE_BYTES = int(os.getenv("MAX_DICOM_UPLOAD_BYTES", str(120 * 1024 * 1024)))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "mammoassist-research-api", "use": "research-only"}


@app.get("/model/status")
def model_status() -> dict[str, Any]:
    return runtime.status()


@app.post("/infer/four-view")
async def infer_four_view(
    lcc: UploadFile = File(...),
    lmlo: UploadFile = File(...),
    rcc: UploadFile = File(...),
    rmlo: UploadFile = File(...),
) -> dict[str, Any]:
    if not runtime.ready:
        raise HTTPException(status_code=503, detail=runtime.status_message)
    uploads = {"LCC": lcc, "LMLO": lmlo, "RCC": rcc, "RMLO": rmlo}
    images: dict[str, np.ndarray] = {}
    checks = []
    for view in VIEWS:
        upload = uploads[view]
        raw = await upload.read(MAX_FILE_BYTES + 1)
        if not raw:
            raise HTTPException(status_code=400, detail=f"{view}: empty upload")
        if len(raw) > MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail=f"{view}: upload exceeds configured file-size limit")
        try:
            array, check, _ = decode_image_bytes(raw, upload.filename or f"{view}.dcm", view)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"{view}: input could not be decoded: {exc}") from exc
        images[view] = array
        checks.append(check.to_dict())
    try:
        model_outputs = runtime.predict(images)
    except ModelNotReady as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Research inference failed: {exc}") from exc
    return {
        "case_id": "NON_IDENTIFYING_RESEARCH_REQUEST",
        "input_checks": checks,
        "model_outputs": model_outputs,
        "notice": "Research software only. A qualified clinician must not use this endpoint as a diagnostic or triage device.",
    }
