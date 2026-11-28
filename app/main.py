"""Minimal inference API.

Run: uvicorn app.main:app --reload
POST /predict with the last 200+ hourly values; returns the next-hour forecast
and the alarm level for the latest observed value.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.features import make_features, FEATURES

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="Time-series anomaly detector")
_bundle = None


def bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(ROOT / "models/models.joblib")
    return _bundle


class Series(BaseModel):
    timestamps: list[str]
    values: list[float]
    sigma: float  # calibration-residual std, from results/metrics or training


@app.post("/predict")
def predict(req: Series):
    if len(req.values) != len(req.timestamps) or len(req.values) < 200:
        raise HTTPException(400, "need >=200 hourly points with matching timestamps")
    s = pd.Series(req.values, index=pd.to_datetime(req.timestamps))
    feats = make_features(s)
    if feats.empty:
        raise HTTPException(400, "not enough history to build features")
    b = bundle()
    x = b["scaler"].transform(feats[FEATURES].tail(1))
    pred = float(np.mean([b["rf"].predict(x)[0], b["xgb"].predict(x)[0]]))
    resid = abs(float(feats["value"].iloc[-1]) - pred)
    level = 0
    for i, k in enumerate((4, 5, 6), start=1):
        if resid >= k * req.sigma:
            level = i
    return {"forecast": pred, "residual": resid,
            "level": ["normal", "caution", "warning", "danger"][level]}
