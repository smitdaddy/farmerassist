import os
import json
import logging
from typing import Optional
from dataclasses import dataclass
import google.generativeai as genai

LOGGER = logging.getLogger(__name__)

@dataclass
class CropDiseaseResult:
    success: bool
    crop: Optional[str] = None
    disease: Optional[str] = None
    severity: Optional[str] = None
    confidence: Optional[str] = None
    diagnosis: Optional[str] = None
    error: Optional[str] = None

class CropDiseaseService:
    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY")
        if self.api_key:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel('gemini-flash-latest')
        else:
            self.model = None

    def is_available(self) -> bool:
        return self.api_key is not None

    def analyze_image(self, image_bytes: bytes, mime_type: str) -> CropDiseaseResult:
        if not self.is_available():
            return CropDiseaseResult(success=False, error="API Key not configured.")
        try:
            prompt = """
            You are an expert agronomist and plant pathologist. 
            Analyze this image of a crop and provide the following information in strict JSON format:
            {
                "crop": "Name of the crop identified",
                "disease": "Name of the disease, pest, or deficiency (or 'Healthy')",
                "severity": "Low, Medium, High, or None",
                "confidence": "High, Medium, or Low",
                "diagnosis": "Detailed diagnosis and treatment recommendations in markdown format."
            }
            Ensure the response is valid JSON only.
            """
            response = self.model.generate_content(
                [prompt, {"mime_type": mime_type, "data": image_bytes}],
                generation_config={"response_mime_type": "application/json"}
            )
            data = json.loads(response.text)
            return CropDiseaseResult(
                success=True,
                crop=data.get("crop"),
                disease=data.get("disease"),
                severity=data.get("severity"),
                confidence=data.get("confidence"),
                diagnosis=data.get("diagnosis")
            )
        except Exception as e:
            LOGGER.exception("Failed to analyze image")
            return CropDiseaseResult(success=False, error=str(e))

_SERVICE = None

def get_crop_disease_service() -> CropDiseaseService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = CropDiseaseService()
    return _SERVICE
