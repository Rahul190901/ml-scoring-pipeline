"""Scoring API.

Loads a model from the MLflow registry (or a local path) and exposes it over
HTTP. The model is loaded once at startup rather than per request - model
loading is far slower than inference, so doing it per call would dominate
latency.
"""
from __future__ import annotations
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class ModelHolder:
    """Keeps the loaded model and the decision threshold together, so the
    service scores exactly the way the training run evaluated."""

    def __init__(self) -> None:
        self.model: Any = None
        self.source: Optional[str] = None
        self.threshold: float = float(os.getenv("DECISION_THRESHOLD", 0.5))

    def load(self, uri: Optional[str] = None) -> str:
        import mlflow

        tracking = os.getenv("MLFLOW_TRACKING_URI")
        if tracking:
            mlflow.set_tracking_uri(tracking)

        uri = uri or os.getenv("MODEL_URI") or "models:/risk-classifier/latest"
        self.model = mlflow.sklearn.load_model(uri)
        self.source = uri
        return uri

    @property
    def ready(self) -> bool:
        return self.model is not None


holder = ModelHolder()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        holder.load()
    except Exception:
        # Start anyway so /health is reachable and the model can be loaded
        # later via POST /reload - a container that refuses to start is harder
        # to debug than one that reports it has no model.
        pass
    yield


app = FastAPI(
    title="ML Scoring Service",
    description="Serves the trained classifier from the MLflow model registry.",
    version="0.1.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    records: List[Dict[str, Any]] = Field(..., description="Rows of feature values")
    threshold: Optional[float] = Field(None, description="Override decision threshold")


class Prediction(BaseModel):
    probability: float
    prediction: int


class PredictResponse(BaseModel):
    predictions: List[Prediction]
    threshold_used: float
    model_source: Optional[str]


class ReloadRequest(BaseModel):
    model_uri: Optional[str] = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": holder.ready, "model_source": holder.source}


@app.post("/reload")
def reload_model(req: ReloadRequest) -> dict:
    try:
        uri = holder.load(req.model_uri)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"could not load model: {exc}")
    return {"model_loaded": True, "model_source": uri}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if not holder.ready:
        raise HTTPException(status_code=503, detail="no model loaded; POST /reload first")
    if not req.records:
        raise HTTPException(status_code=400, detail="records must not be empty")

    threshold = req.threshold if req.threshold is not None else holder.threshold
    frame = pd.DataFrame(req.records)

    try:
        proba = holder.model.predict_proba(frame)[:, 1]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"scoring failed: {exc}")

    return PredictResponse(
        predictions=[
            Prediction(probability=float(p), prediction=int(p >= threshold)) for p in proba
        ],
        threshold_used=threshold,
        model_source=holder.source,
    )
