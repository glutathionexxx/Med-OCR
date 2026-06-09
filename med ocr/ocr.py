import os
import cv2
import numpy as np
import re
import json
import requests
import easyocr

# ── OCR engine — loaded once at startup ──────────────────────────────────────
ocr_engine = easyocr.Reader(['en'], verbose=False)


# ── Step 1: Preprocess ────────────────────────────────────────────────────────
def preprocess_image(img: np.ndarray) -> np.ndarray:
    """Convert to grayscale — keeps it simple, EasyOCR handles the rest."""
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


# ── Step 2: OCR ───────────────────────────────────────────────────────────────
def run_ocr(img: np.ndarray) -> list:
    """Run EasyOCR and return structured region list."""
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    results = ocr_engine.readtext(img)

    regions = []
    for (box, text, confidence) in results:
        ys = [pt[1] for pt in box]
        regions.append({
            "text":       text.strip(),
            "confidence": round(float(confidence), 3),
            "box":        box,
            "box_height": max(ys) - min(ys),
            "box_top":    min(ys),
        })
    return regions


# ── Step 3: LLM extraction ────────────────────────────────────────────────────
def parse_with_llm(regions: list) -> dict:
    """Send OCR regions to LLM and extract structured medication data."""

    clean_regions = sorted(
        [r for r in regions if r["confidence"] >= 0.40 and len(r["text"].strip()) > 1],
        key=lambda r: r["box_top"]
    )

    if not clean_regions:
        return {"brand_name": None, "scientific_name": None,
                "dosage": None, "confidence": 0.0}

    full_text = " | ".join(r["text"] for r in clean_regions)
    best_conf = max(r["confidence"] for r in clean_regions)

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        best = max(clean_regions, key=lambda r: r["box_height"] * r["confidence"])
        return {"brand_name": best["text"], "scientific_name": None,
                "dosage": None, "confidence": best["confidence"]}

    def make_request(messages):
        return requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "openrouter/auto",
                "temperature": 0.1,
                "max_tokens": 200,
                "messages": messages
            },
            timeout=30
        )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a pharmacist reading a medication label. "
                "Reply ONLY with a valid JSON object. "
                "No explanation, no markdown, no code fences."
            )
        },
        {
            "role": "user",
            "content": (
                "Extract medication info from this OCR text from a "
                "medication box or pharmacy label.\n"
                "The text may contain Arabic, English, dates, pharmacy "
                "names, patient info — ignore all of that.\n\n"
                f"OCR text: {full_text}\n\n"
                "Extract exactly these three fields:\n"
                "- brand_name: the trade/commercial name "
                "(e.g. TYLENOL, Augmentin, Bufomix, Feroglobin). "
                "NOT the manufacturer or company name.\n"
                "- scientific_name: the active ingredient or generic name "
                "(e.g. acetaminophen, amoxicillin, budesonide-formoterol). "
                "If format is 'generic (Brand)' the generic goes here. "
                "If brand and generic are the same set both equal. "
                "For multi-ingredient supplements set to null.\n"
                "- dosage: strength and/or instructions "
                "(e.g. 500mg, 1g, inhale 1 puff morning and evening)\n\n"
                "If any field cannot be determined use JSON null.\n"
                "Output ONLY valid JSON, no explanation:\n"
                '{"brand_name": ..., "scientific_name": ..., "dosage": ...}'
            )
        }
    ]

    try:
        response = make_request(messages)

        # Retry once on rate limit
        if response.status_code == 429:
            import time
            time.sleep(3)
            response = make_request(messages)

        response.raise_for_status()

        raw = response.json()["choices"][0]["message"]["content"].strip()
        # Strip thinking tags from reasoning models
        raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
        # Strip markdown fences
        raw = raw.replace("```json", "").replace("```", "").strip()
        # Extract JSON object even if model adds surrounding text
        json_match = re.search(r'\{.*?\}', raw, re.DOTALL)
        if not json_match:
            raise ValueError("No JSON found in LLM response")
        parsed = json.loads(json_match.group(0))

        def clean(val):
            if val in (None, "null", "none", "None", "", "N/A", "n/a",
                       "not found", "unknown", "None provided", "not provided"):
                return None
            return str(val).strip()

        return {
            "brand_name":      clean(parsed.get("brand_name")),
            "scientific_name": clean(parsed.get("scientific_name")),
            "dosage":          clean(parsed.get("dosage")),
            "confidence":      best_conf
        }

    except requests.exceptions.RequestException as e:
        print(f"API request failed: {e}")
        best = max(clean_regions, key=lambda r: r["box_height"] * r["confidence"])
        return {"brand_name": best["text"], "scientific_name": None,
                "dosage": None, "confidence": best["confidence"]}

    except (json.JSONDecodeError, KeyError, ValueError) as e:
        print(f"Parsing failed: {e}")
        best = max(clean_regions, key=lambda r: r["box_height"] * r["confidence"])
        return {"brand_name": best["text"], "scientific_name": None,
                "dosage": None, "confidence": best["confidence"]}


# ── Step 4: Main entry point ──────────────────────────────────────────────────
def extract_medication_name(image_bytes: bytes) -> dict:
    """Full pipeline: raw image bytes → structured medication JSON."""

    try:
        np_arr = np.frombuffer(image_bytes, np.uint8)
        img    = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception as e:
        return {"success": False, "name": None, "confidence": 0.0,
                "additional_info": None, "error": f"IMAGE_DECODE_FAILED: {e}"}

    if img is None:
        return {"success": False, "name": None, "confidence": 0.0,
                "additional_info": None, "error": "INVALID_IMAGE"}

    try:
        processed = preprocess_image(img)
    except Exception as e:
        return {"success": False, "name": None, "confidence": 0.0,
                "additional_info": None, "error": f"PREPROCESSING_FAILED: {e}"}

    try:
        regions = run_ocr(processed)
    except Exception as e:
        return {"success": False, "name": None, "confidence": 0.0,
                "additional_info": None, "error": f"OCR_FAILED: {e}"}

    if not regions:
        return {"success": False, "name": None, "confidence": 0.0,
                "additional_info": None, "error": "NO_TEXT_FOUND"}

    try:
        parsed = parse_with_llm(regions)
    except Exception as e:
        return {"success": False, "name": None, "confidence": 0.0,
                "additional_info": None, "error": f"LLM_PARSING_FAILED: {e}"}

    if parsed.get("brand_name") is None:
        return {"success": False, "name": None, "confidence": 0.0,
                "additional_info": None, "error": "DRUG_NAME_NOT_IDENTIFIED"}

    return {
        "success":    True,
        "name":       parsed["brand_name"],
        "confidence": parsed["confidence"],
        "additional_info": {
            "dosage":          parsed.get("dosage"),
            "scientific_name": parsed.get("scientific_name"),
        },
        "error": None
    }
