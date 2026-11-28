"""Feature engineering for one-step-ahead forecasting.

Lags 1-3 are deliberately excluded: the series is so autocorrelated that a model
given the previous hour mostly copies it, which hides anomalies in the residuals.
"""
import numpy as np
import pandas as pd

LAGS = [24, 48, 168]


def make_features(s: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"value": s})
    hour = df.index.hour
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
    for lag in LAGS:
        df[f"lag_{lag}"] = s.shift(lag)
    # Rolling stats use data up to t-24 only, so no recent-value leakage.
    past = s.shift(24)
    df["roll_mean_24"] = past.rolling(24).mean()
    df["roll_std_24"] = past.rolling(24).std()
    df["lag24_minus_roll"] = df["lag_24"] - df["roll_mean_24"]
    return df.dropna()


FEATURES = ["hour_sin", "hour_cos", "is_weekend",
            *[f"lag_{l}" for l in LAGS],
            "roll_mean_24", "roll_std_24", "lag24_minus_roll"]
