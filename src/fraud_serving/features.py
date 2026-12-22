"""Shared feature engineering.

This module is the single source of truth for features. The training
pipeline and the serving API both call build_features(), so the model is
always scored on features computed exactly the way it was trained on.
That train/serve consistency is the point of the project.
"""
from __future__ import annotations

import pandas as pd

HOME_COUNTRY = "US"
HIGH_RISK_CATEGORIES = {"electronics", "travel", "atm"}

FEATURE_COLUMNS = [
    "amount",
    "hour",
    "is_night",
    "is_foreign",
    "is_high_risk_category",
    "device_age_days",
    "is_new_device",
    "txn_count_24h",
    "amount_x_velocity",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw transactions into the model's feature frame."""
    out = pd.DataFrame(index=df.index)
    out["amount"] = df["amount"].astype(float)
    out["hour"] = df["hour"].astype(int)
    out["is_night"] = (out["hour"] < 6).astype(int)
    out["is_foreign"] = (df["country"] != HOME_COUNTRY).astype(int)
    out["is_high_risk_category"] = df["merchant_category"].isin(HIGH_RISK_CATEGORIES).astype(int)
    out["device_age_days"] = df["device_age_days"].astype(int)
    out["is_new_device"] = (out["device_age_days"] < 30).astype(int)
    out["txn_count_24h"] = df["txn_count_24h"].astype(int)
    out["amount_x_velocity"] = out["amount"] * out["txn_count_24h"]
    return out[FEATURE_COLUMNS]
