"""
FastAPI REST API — Crop Yield Prediction Service
=================================================

Endpoints:
  GET  /              — health check
  GET  /health        — detailed health with model info
  POST /predict       — single prediction
  POST /predict/batch — batch predictions (up to 100 rows)
  GET  /model/info    — model metadata
  GET  /docs          — auto-generated Swagger UI (FastAPI default)

Design decisions:
  - Pydantic models for request/response validation (no silent bad inputs)
  - Global model loading at startup (not per-request — expensive)
  - Structured JSON responses with status + data fields
  - HTTP 422 on validation errors (FastAPI default)
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional
import numpy as np
import os
from pathlib import Path

# ── Pydantic schemas ──────────────────────────────────────────────────────────

class CropInput(BaseModel):
    """Single prediction input — all agronomic features."""
    soil_ph:          float = Field(..., ge=4.0, le=9.0,   description="Soil pH (4.0–9.0)")
    organic_matter:   float = Field(..., ge=0.1, le=10.0,  description="Organic matter (%)")
    nitrogen_kg_ha:   float = Field(..., ge=0,   le=200,   description="Nitrogen applied (kg/ha)")
    phosphorus:       float = Field(..., ge=0,   le=150,   description="Phosphorus (kg/ha)")
    rainfall_mm:      float = Field(..., ge=0,   le=1000,  description="Growing season rainfall (mm)")
    temperature_c:    float = Field(..., ge=10,  le=45,    description="Mean temperature (°C)")
    solar_rad:        float = Field(..., ge=5,   le=35,    description="Solar radiation (MJ/m²/day)")
    crop_type:        str   = Field(...,                   description="Crop: Maize|Cassava|Rice|Soybean|Tomato")
    irrigation:       int   = Field(..., ge=0,   le=1,     description="Irrigated (1) or rainfed (0)")
    variety_improved: int   = Field(..., ge=0,   le=1,     description="Improved variety (1) or local (0)")
    region:           str   = Field(...,                   description="Region: Accra|Kumasi|Tamale|Cape Coast")
    season:           str   = Field(...,                   description="Season: Major|Minor")

    @field_validator("crop_type")
    @classmethod
    def validate_crop(cls, v):
        valid = {"Maize","Cassava","Rice","Soybean","Tomato"}
        if v not in valid:
            raise ValueError(f"crop_type must be one of {valid}")
        return v

    @field_validator("region")
    @classmethod
    def validate_region(cls, v):
        valid = {"Accra","Kumasi","Tamale","Cape Coast"}
        if v not in valid:
            raise ValueError(f"region must be one of {valid}")
        return v

    @field_validator("season")
    @classmethod
    def validate_season(cls, v):
        if v not in {"Major","Minor"}:
            raise ValueError("season must be 'Major' or 'Minor'")
        return v


class PredictionResponse(BaseModel):
    status:            str
    prediction_kg_ha:  float
    ci_lower_kg_ha:    float
    ci_upper_kg_ha:    float
    input_summary:     dict


class BatchRequest(BaseModel):
    records: List[CropInput] = Field(..., max_length=100)


class BatchResponse(BaseModel):
    status:      str
    n_records:   int
    predictions: List[dict]


class HealthResponse(BaseModel):
    status:      str
    model_loaded: bool
    model_path:  str
    api_version: str


# ── App & startup ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="Crop Yield Prediction API",
    description=(
        "ML-powered crop yield forecasting for Ghana. "
        "Predicts yield (kg/ha) from soil, climate, and management inputs. "
        "Module 07 of the AbubakarMA GitHub portfolio."
    ),
    version="1.0.0",
    contact={"name": "Abubakar Mamudu Alutiba", "url": "https://github.com/AbubakarMA"},
)

# Global predictor — loaded once at startup
_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        from ..models.predictor import PredictionService
        model_path = os.getenv(
            "MODEL_PATH", "artifacts/gradientboosting_model.joblib"
        )
        prep_path = os.getenv(
            "PREPROCESSOR_PATH", "data/processed/preprocessor.joblib"
        )
        if not Path(model_path).exists():
            raise RuntimeError(
                f"Model not found at {model_path}. "
                "Run 'python main.py --train' first."
            )
        _predictor = PredictionService(model_path, prep_path)
    return _predictor


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", response_model=dict)
def root():
    return {
        "service": "Crop Yield Prediction API",
        "version": "1.0.0",
        "docs":    "/docs",
        "health":  "/health",
    }


@app.get("/health", response_model=HealthResponse)
def health():
    try:
        p = get_predictor()
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_path=p.model_path,
            api_version="1.0.0",
        )
    except Exception as e:
        return HealthResponse(
            status=f"degraded: {e}",
            model_loaded=False,
            model_path="not loaded",
            api_version="1.0.0",
        )


@app.post("/predict", response_model=PredictionResponse)
def predict(data: CropInput):
    """
    Predict crop yield for a single field.

    Returns predicted yield (kg/ha) with a 90% confidence interval.
    """
    try:
        predictor = get_predictor()
        result    = predictor.predict(data.model_dump())
        return PredictionResponse(
            status="ok",
            prediction_kg_ha=result["prediction_kg_ha"],
            ci_lower_kg_ha=result["ci_lower_kg_ha"],
            ci_upper_kg_ha=result["ci_upper_kg_ha"],
            input_summary={
                "crop_type": data.crop_type,
                "region":    data.region,
                "season":    data.season,
            },
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    """Batch prediction — up to 100 rows."""
    try:
        predictor = get_predictor()
        records   = [r.model_dump() for r in req.records]
        preds     = predictor.predict_batch(records)
        return BatchResponse(
            status="ok",
            n_records=len(preds),
            predictions=preds,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/info", response_model=dict)
def model_info():
    """Return model metadata and feature list."""
    try:
        p = get_predictor()
        return {
            "model_path":  p.model_path,
            "model_type":  type(p.model).__name__,
            "features":    p.feature_names(),
            "target":      "yield_kg_ha",
            "target_transform": "log1p (predictions are back-transformed with expm1)",
        }
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
