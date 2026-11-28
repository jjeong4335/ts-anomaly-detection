"""Turn forecast residuals into multi-level alarms."""
import numpy as np
import pandas as pd

LEVELS = {1: "caution", 2: "warning", 3: "danger"}


def sigma_levels(residuals: np.ndarray, sigma: float, ks=(4, 5, 6)) -> np.ndarray:
    """0 = normal, 1/2/3 = |residual| beyond ks[0]/ks[1]/ks[2] sigma."""
    a = np.abs(residuals)
    level = np.zeros(len(a), dtype=int)
    for i, k in enumerate(ks, start=1):
        level[a >= k * sigma] = i
    return level


def ensemble_and(level_a: np.ndarray, level_b: np.ndarray) -> np.ndarray:
    """Flag only where both models agree; keep the lower (more conservative) level."""
    return np.minimum(level_a, level_b)


def to_frame(index, actual, pred, level) -> pd.DataFrame:
    return pd.DataFrame({"actual": actual, "pred": pred, "level": level}, index=index)
