"""FastAPI serving app for the fraud model.

Exposes the trained model over HTTP:

  GET  /health  -> liveness + whether the model artifact is loaded
  POST /score   -> one raw transaction in, fraud probability out

The /score path reuses the exact same build_features() pipeline that
training used, so a transaction is featurized identically at serve time
and at train time. That train/serve consistency is the point of the
project.

The model artifact (artifacts/model.joblib, produced by train.py) is
loaded lazily on first use and cached, so importing this module is cheap
and the app can still answer /health if the artifact is missing.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from fraud_serving.features import build_features
from fraud_serving.train import MODEL_FILENAME

ARTIFACT_PATH = Path(__file__).resolve().parents[2] / "artifacts" / MODEL_FILENAME

# Score at or above this probability is treated as fraud.
FRAUD_THRESHOLD = 0.5


class Transaction(BaseModel):
    """One raw transaction, in the same shape the generator produces."""

    amount: float = Field(gt=0)
    hour: int = Field(ge=0, le=23)
    country: str
    merchant_category: str
    device_age_days: int = Field(ge=0)
    txn_count_24h: int = Field(ge=0)


class ScoreResponse(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float


@lru_cache(maxsize=1)
def _load_model():
    return joblib.load(ARTIFACT_PATH)


def model_is_loaded() -> bool:
    return ARTIFACT_PATH.exists()


app = FastAPI(title="Realtime Fraud Model Serving", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": model_is_loaded()}


@app.post("/score", response_model=ScoreResponse)
def score(transaction: Transaction) -> ScoreResponse:
    raw = pd.DataFrame([transaction.model_dump()])
    features = build_features(raw)
    probability = float(_load_model().predict_proba(features)[0, 1])
    return ScoreResponse(
        fraud_probability=probability,
        is_fraud=probability >= FRAUD_THRESHOLD,
        threshold=FRAUD_THRESHOLD,
    )
