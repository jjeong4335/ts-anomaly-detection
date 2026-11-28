"""Simulate production monitoring over the test period.

Every day (24 new hourly points):
  1. score the day with the current registry version (alarms at 4/5/6 sigma)
  2. drop alarm points, compare the last 7 days of residuals with the
     reference residuals of the current version (src/drift.py)
  3. on drift: recalibrate = recompute sigma and the reference residuals
     from the last 7 days and register a new version (models are reused;
     retraining is a heavier option left as a flag)

Usage:  python -m src.monitor   (run python -m src.train first)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import registry
from src.data import load_series, load_windows, label_points
from src.detect import sigma_levels
from src.drift import check
from src.evaluate import point_metrics, window_metrics
from src.features import make_features, FEATURES
from src.train import CALIB, TEST

ROOT = Path(__file__).resolve().parents[1]
MODEL = "xgb"
LOOKBACK_DAYS = 7
CONFIRM_DAYS = 2          # drift must persist this many daily checks
MAX_ALARM_RATE = 0.03     # above this, recent data is likely an incident, not drift


def predict(bundle, df):
    return bundle[MODEL].predict(bundle["scaler"].transform(df[FEATURES]))


def run(recalibrate: bool = True):
    df = make_features(load_series())
    bundle, meta = registry.load()
    calib = df.loc[CALIB[0]:CALIB[1]]
    ref = calib["value"].values - predict(bundle, calib)
    sigma = meta["sigma"][MODEL]
    version = meta["version"]

    test = df.loc[TEST[0]:TEST[1]]
    rows, scored, streak = [], [], 0
    for day, chunk in test.groupby(test.index.date):
        resid = chunk["value"].values - predict(bundle, chunk)
        level = sigma_levels(resid, sigma)
        scored.append(pd.DataFrame({"resid": resid, "level": level, "version": version},
                                   index=chunk.index))
        hist = pd.concat(scored).iloc[-24 * LOOKBACK_DAYS:]
        normal = hist.loc[hist["level"] == 0, "resid"].values
        r = check(ref, normal)
        streak = streak + 1 if r.drift else 0
        alarm_rate = float((hist["level"] > 0).mean())
        action = ""
        if r.drift and recalibrate and alarm_rate > MAX_ALARM_RATE:
            action = f"hold: alarm rate {alarm_rate:.0%} in lookback, needs review"
        elif streak >= CONFIRM_DAYS and recalibrate:
            streak = 0
            new_sigma = float(normal.std())
            version = registry.save_version(
                bundle, {**meta["sigma"], MODEL: new_sigma}, parent=version,
                reason=f"recalibration after drift on {day}",
                extra={"drift": {"mean_shift": r.mean_shift, "std_ratio": r.std_ratio,
                                 "ks_pvalue": r.ks_pvalue}})
            meta = registry.load(version)[1]
            action = f"recalibrated -> {version} (sigma {sigma:.2f} -> {new_sigma:.2f})"
            sigma, ref = new_sigma, normal
        rows.append({"date": str(day), "version": version, "sigma": round(sigma, 3),
                     "alarms": int((level > 0).sum()), "alarm_rate_7d": round(alarm_rate, 3), "mean_shift": r.mean_shift,
                     "std_ratio": r.std_ratio, "ks_p": f"{r.ks_pvalue:.1e}",
                     "drift": r.drift, "action": action})

    out = pd.concat(scored)
    y = label_points(out.index, load_windows()).values
    flagged = out["level"].values > 0
    summary = {**{k: round(v, 3) for k, v in point_metrics(y, flagged).items()},
               **window_metrics(out.index, flagged, load_windows())}
    return pd.DataFrame(rows), out, summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-recalibrate", action="store_true")
    a = p.parse_args()
    log, out, summary = run(recalibrate=not a.no_recalibrate)
    (ROOT / "results").mkdir(exist_ok=True)
    log.to_csv(ROOT / "results/drift_log.csv", index=False)
    out.to_csv(ROOT / "results/monitor_scores.csv")
    print(log.to_string(index=False))
    print("\nsummary:", summary)
    print("\nregistry:", [(m["version"], m["reason"]) for m in registry.history()])


if __name__ == "__main__":
    main()
