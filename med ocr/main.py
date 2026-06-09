import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from ocr import extract_medication_name

app = FastAPI(title="Medication Scan Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict to your ASP.NET server URL in production
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


class AdditionalInfo(BaseModel):
    dosage:          Optional[str] = None
    scientific_name: Optional[str] = None


class ScanResponse(BaseModel):
    success:         bool
    name:            Optional[str]    = None
    confidence:      float
    additional_info: Optional[AdditionalInfo] = None
    error:           Optional[str]    = None


@app.post("/scan", response_model=ScanResponse)
async def scan_medication(file: UploadFile = File(...)):
    """
    Accepts a medication box or prescription label photo.
    Returns extracted drug name, dosage, and scientific name.

    ASP.NET usage:
        POST https://your-service-url/scan
        Content-Type: multipart/form-data
        Body: file = <image bytes>
    """
    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file received.")

    result = extract_medication_name(image_bytes)

    return ScanResponse(
        success    = result["success"],
        name       = result["name"],
        confidence = result["confidence"],
        error      = result["error"],
        additional_info = AdditionalInfo(**result["additional_info"])
                          if result.get("additional_info") else None
    )


@app.get("/health")
def health():
    return {"status": "ok"}
