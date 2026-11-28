"""Train baseline / RandomForest / XGBoost forecasters and run detection.

Usage:  python -m src.train
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.data import load_series, load_windows, label_points
from src.detect import sigma_levels, ensemble_and
from src.evaluate import point_metrics, window_metrics
from src.features import make_features, FEATURES
from src import registry

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
MODELS = ROOT / "models"

# Time-ordered split. Train/calibration hold no labeled anomaly windows.
TRAIN = ("2013-12-18", "2014-01-19")
CALIB = ("2014-01-20", "2014-01-26")
TEST = ("2014-01-27", "2014-02-20")


def split(df):
    return [df.loc[a:b] for a, b in (TRAIN, CALIB, TEST)]


def main():
    OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    df = make_features(load_series())
    train, calib, test = split(df)

    scaler = StandardScaler().fit(train[FEATURES])  # fit on train only
    X = {n: scaler.transform(d[FEATURES]) for n, d in
         [("train", train), ("calib", calib), ("test", test)]}

    models = {
        "rf": RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                    random_state=42, n_jobs=-1),
        "xgb": XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, random_state=42),
    }
    preds = {"baseline": {"calib": calib["lag_24"].values, "test": test["lag_24"].values}}
    for name, m in models.items():
        m.fit(X["train"], train["value"])
        preds[name] = {"calib": m.predict(X["calib"]), "test": m.predict(X["test"])}
    bundle = {"scaler": scaler, **models}
    joblib.dump(bundle, MODELS / "models.joblib")

    windows = load_windows()
    y_test = label_points(test.index, windows).values
    report = {"forecast": {}, "detection": {}}
    levels = {}

    for name, p in preds.items():
        report["forecast"][name] = {
            "calib_MAE": round(mean_absolute_error(calib["value"], p["calib"]), 3),
            "calib_RMSE": round(root_mean_squared_error(calib["value"], p["calib"]), 3),
        }
        # Sigma comes from calibration residuals (normal data), never from test.
        sigma = np.std(calib["value"].values - p["calib"])
        resid = test["value"].values - p["test"]
        for k in (3, 4, 5, 6):
            flagged = np.abs(resid) >= k * sigma
            report["detection"][f"{name}@{k}sigma"] = {
                **{m: round(v, 3) for m, v in point_metrics(y_test, flagged).items()},
                **window_metrics(test.index, flagged, windows)}
        levels[name] = sigma_levels(resid, sigma)

    sigmas = {n: float(np.std(calib["value"].values - preds[n]["calib"])) for n in ("rf", "xgb")}
    registry.reset()
    v = registry.save_version(bundle, sigmas, reason="initial training",
                              extra={"train": TRAIN, "calib": CALIB})
    print(f"registered {v}")

    both = ensemble_and(levels["rf"], levels["xgb"])
    report["detection"]["rf_and_xgb@4sigma"] = {
        **{m: round(v, 3) for m, v in point_metrics(y_test, both >= 1).items()},
        **window_metrics(test.index, both >= 1, windows)}
    report["alarm_counts_rf_and_xgb"] = {
        "caution": int((both == 1).sum()), "warning": int((both == 2).sum()),
        "danger": int((both == 3).sum())}

    pd.DataFrame({"actual": test["value"], "rf": preds["rf"]["test"],
                  "xgb": preds["xgb"]["test"], "level": both, "label": y_test},
                 index=test.index).to_csv(OUT / "test_predictions.csv")
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
