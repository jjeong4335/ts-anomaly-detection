"""Residual-distribution drift checks.

An anomaly is a short, large residual. Drift is a sustained change in the
*normal* residual distribution (bias or spread), which makes a fixed sigma
threshold wrong. To tell them apart, points already flagged as alarms are
excluded before comparing a recent window with the reference residuals.
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import ks_2samp


@dataclass
class DriftResult:
    mean_shift: float   # |recent mean - ref mean| / ref std
    std_ratio: float    # recent std / ref std
    ks_pvalue: float
    drift: bool


def check(ref: np.ndarray, recent: np.ndarray, *, mean_tol=1.0, std_tol=1.5,
          p_tol=0.01, min_points=48) -> DriftResult:
    ref, recent = np.asarray(ref), np.asarray(recent)
    if len(recent) < min_points:
        return DriftResult(np.nan, np.nan, np.nan, False)
    s = ref.std()
    mean_shift = abs(recent.mean() - ref.mean()) / s
    std_ratio = recent.std() / s
    p = ks_2samp(ref, recent).pvalue
    # KS alone is too sensitive on hundreds of points; require a practical effect too.
    drift = p < p_tol and (mean_shift > mean_tol or std_ratio > std_tol or std_ratio < 1 / std_tol)
    return DriftResult(round(mean_shift, 3), round(std_ratio, 3), float(p), bool(drift))
