"""FastAPI backend serving the Customer Churn Prediction model and web UI."""

import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.parser import parse_customer_text
from app.preprocessing import FEATURE_COLUMNS
from app.schemas import (
    CustomerFeatures,
    PredictionResponse,
    RiskDriver,
    TextParseRequest,
    TextParseResponse,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
STATIC_DIR = ROOT_DIR / "static"
PIPELINE_PATH = MODELS_DIR / "churn_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts customer churn from structured form data or text input.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_pipeline = None
_metadata: dict = {}


def _load_artifacts() -> tuple:
    global _pipeline, _metadata
    if _pipeline is None:
        if not PIPELINE_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Trained model not found. Run `python train.py` first.",
            )
        _pipeline = joblib.load(PIPELINE_PATH)
    if not _metadata and METADATA_PATH.exists():
        _metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return _pipeline, _metadata


def _build_driver_note(feature: str, value: str) -> str:
    """Return a concise human-readable note explaining the customer's value."""
    if feature == "Contract" and value == "Month-to-month":
        return "Month-to-month contracts have higher churn risk than annual contracts."
    if feature == "tenure":
        months = int(float(value))
        return "Short tenure is associated with higher churn risk." if months < 12 else "Longer tenure reduces churn risk."
    if feature == "InternetService" and value == "Fiber optic":
        return "Fiber optic customers show elevated churn rates in this dataset."
    if feature == "PaymentMethod" and value == "Electronic check":
        return "Electronic check payments correlate with higher churn."
    if feature in {"OnlineSecurity", "TechSupport"} and value == "No":
        return f"Lack of {feature} is linked to higher churn."
    return f"Current value: {value}"


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the lightweight web UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check() -> dict:
    """Report API and model readiness."""
    model_ready = PIPELINE_PATH.exists()
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.exists() else {}
    return {
        "status": "ok",
        "model_ready": model_ready,
        "selected_model": metadata.get("selected_model"),
        "test_accuracy": metadata.get("test_accuracy"),
    }


@app.post("/api/parse-text", response_model=TextParseResponse)
def parse_text_endpoint(payload: TextParseRequest) -> TextParseResponse:
    """Parse raw text into structured CustomerFeatures for review or prediction."""
    return parse_customer_text(payload.text)


@app.post("/api/predict", response_model=PredictionResponse)
def predict_churn(features: CustomerFeatures) -> PredictionResponse:
    """Run the trained ML pipeline on validated customer features."""
    pipeline, metadata = _load_artifacts()

    row = pd.DataFrame([features.model_dump()], columns=FEATURE_COLUMNS)
    prob = float(pipeline.predict_proba(row)[0][1])
    pred_label = "Yes" if prob >= 0.5 else "No"

    if prob >= 0.65:
        risk_level = "High"
    elif prob >= 0.35:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    importance_map: dict[str, float] = metadata.get("feature_importance", {})
    feature_dict = features.model_dump()
    top_drivers = [
        RiskDriver(
            feature=feat,
            value=str(feature_dict[feat]),
            importance=round(imp * 100, 1),
            note=_build_driver_note(feat, str(feature_dict[feat])),
        )
        for feat, imp in list(importance_map.items())[:5]
        if feat in feature_dict
    ]

    return PredictionResponse(
        churn_prediction=pred_label,
        churn_probability=round(prob * 100, 1),
        risk_level=risk_level,
        model_name=metadata.get("selected_model", "ChurnPipeline"),
        model_accuracy=round(float(metadata.get("test_accuracy", 0.0)) * 100, 1),
        top_drivers=top_drivers,
    )
