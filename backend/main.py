"""FastAPI application exposing predictive maintenance inference and analytics endpoints."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import (
    BulkPredictionResponse,
    MachinePredictionRequest,
    SinglePredictionResponse,
)
from backend.service import ArtifactLoadError, get_prediction_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload the trained pipeline and SHAP explainer once on startup."""
    get_prediction_service()
    yield


app = FastAPI(
    title="Predictive Maintenance API",
    description="Industrial machine failure prediction, bulk CSV scoring, performance metrics, and SHAP explainability API built on the AI4I 2020 dataset.",
    version="1.0.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
    lifespan=lifespan,
)

raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
if "*" in allowed_origins:
    allow_origins = ["*"]
else:
    allow_origins = allowed_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _service():
    try:
        return get_prediction_service()
    except ArtifactLoadError as exc:
        raise HTTPException(status_code=503, detail="Model service unavailable. Trained artifacts not loaded.") from exc


@app.get("/api/health", tags=["System"])
def health_check() -> dict[str, Any]:
    """Verify API readiness and trained model status without exposing internal paths."""
    service = _service()
    return {
        "status": "ok",
        "model_loaded": service.pipeline is not None,
        "selected_model": service.selected_model,
        "decision_threshold": service.threshold,
        "dataset_records": service.eda_stats["dataset_info"]["total_records"],
    }


@app.get("/api/dashboard", tags=["Analytics"])
def get_dashboard() -> dict[str, Any]:
    """Return actual dataset EDA statistics, model identity, and decision threshold."""
    service = _service()
    return {
        **service.eda_stats,
        "selected_model": service.selected_model,
        "decision_threshold": service.threshold,
        "test_metrics_summary": service.metadata.get("test_metrics_summary", {}),
    }


@app.post("/api/predict", response_model=SinglePredictionResponse, tags=["Prediction"])
def predict_single_machine(payload: MachinePredictionRequest) -> SinglePredictionResponse:
    """Predict failure risk and per-feature SHAP contributions for a single machine."""
    service = _service()
    return service.predict_single(payload)


@app.post("/api/predict/bulk", response_model=BulkPredictionResponse, tags=["Prediction"])
async def predict_bulk_machines(file: UploadFile = File(...)) -> BulkPredictionResponse:
    """Validate an uploaded CSV file and predict machine failure risk for all valid records."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded file name.")
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    content = await file.read()
    service = _service()
    try:
        return service.predict_bulk_csv(content)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/model-performance", tags=["Analytics"])
def get_model_performance() -> dict[str, Any]:
    """Return actual validation model comparisons, threshold sweep, ROC/PR curves, and test evaluation."""
    service = _service()
    return service.evaluation_results


@app.get("/api/explainability", tags=["Analytics"])
def get_explainability() -> dict[str, Any]:
    """Return SHAP global feature importance, summary distributions, and sample machine explanations."""
    service = _service()
    return service.explainability_summary
