"""Minimal inference API.

Run: uvicorn app.main:app --reload
POST /predict with the last 200+ hourly values; returns the forecast for the
latest point and its alarm level, using the LATEST version in the model registry
(so a recalibrated sigma is picked up without code changes).
"""
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src import registry
from src.features import make_features, FEATURES

app = FastAPI(title="Time-series anomaly detector")


class Series(BaseModel):
    timestamps: list[str]
    values: list[float]


@app.post("/predict")
def predict(req: Series):
    if len(req.values) != len(req.timestamps) or len(req.values) < 200:
        raise HTTPException(400, "need >=200 hourly points with matching timestamps")
    s = pd.Series(req.values, index=pd.to_datetime(req.timestamps))
    feats = make_features(s)
    if feats.empty:
        raise HTTPException(400, "not enough history to build features")
    b, meta = registry.load()
    x = b["scaler"].transform(feats[FEATURES].tail(1))
    pred = float(b["xgb"].predict(x)[0])
    resid = abs(float(feats["value"].iloc[-1]) - pred)
    sigma = meta["sigma"]["xgb"]
    level = 0
    for i, k in enumerate((4, 5, 6), start=1):
        if resid >= k * sigma:
            level = i
    return {"model_version": meta["version"], "forecast": pred, "residual": resid,
            "level": ["normal", "caution", "warning", "danger"][level]}


@app.get("/versions")
def versions():
    return registry.history()
