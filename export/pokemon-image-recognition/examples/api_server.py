"""Minimal FastAPI server wrapping mintucode/pokemon-image-recognition.

Install:
    pip install fastapi uvicorn python-multipart -r requirements.txt

Run:
    uvicorn examples.api_server:app --host 0.0.0.0 --port 8000

Test:
    curl -X POST http://localhost:8000/predict -F "file=@pikachu.jpg"
"""

from __future__ import annotations

from pathlib import Path
import sys

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predict import PokemonDetector  # noqa: E402

app = FastAPI(title="Pokémon Image Recognition API", version="1.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = PokemonDetector()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "num_classes": len(detector.labels),
        "min_logit": detector.min_logit,
        "min_confidence_percent": detector.min_confidence,
        "high_confidence_logit": detector.high_confidence_logit,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    top_k: int = Query(default=5, ge=1, le=20),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    try:
        result = detector.identify(raw, top_k=top_k)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    if not result["recognized"]:
        return {
            "recognized": False,
            "message": result["message"],
            "top_match": None,
            "predictions": [],
            "family_forms": [],
        }

    return {
        "recognized": True,
        "message": result["message"],
        "top_match": result["match"],
        "predictions": result["predictions"],
        "family_forms": detector.get_family(result["match"]["chain_id"]),
    }
