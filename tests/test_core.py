import numpy as np
import pandas as pd

from src.detect import sigma_levels, ensemble_and
from src.evaluate import window_metrics
from src.features import make_features, FEATURES


def _series(n=400):
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    return pd.Series(np.sin(np.arange(n) * 2 * np.pi / 24), index=idx)


def test_features_have_no_short_lags():
    df = make_features(_series())
    assert set(FEATURES) <= set(df.columns)
    assert not any(c in df.columns for c in ["lag_1", "lag_2", "lag_3"])
    assert not df[FEATURES].isna().any().any()


def test_sigma_levels():
    lv = sigma_levels(np.array([0.0, 4.2, 5.5, -7.0]), sigma=1.0)
    assert lv.tolist() == [0, 1, 2, 3]


def test_ensemble_keeps_lower_level():
    assert ensemble_and(np.array([3, 1, 0]), np.array([2, 0, 3])).tolist() == [2, 0, 0]


def test_window_metrics():
    idx = pd.date_range("2024-01-01", periods=10, freq="1h")
    flagged = [0, 0, 1, 0, 0, 0, 0, 0, 1, 0]
    w = [(idx[1], idx[3])]
    assert window_metrics(idx, flagged, w) == {"windows_detected": "1/1", "false_alarm_hours": 1}


def test_drift_check_flags_shift_not_noise():
    from src.drift import check
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 500)
    assert not check(ref, rng.normal(0, 1, 168)).drift
    assert check(ref, rng.normal(2, 1, 168)).drift      # bias
    assert check(ref, rng.normal(0, 2.5, 168)).drift    # spread


def test_registry_versions(tmp_path, monkeypatch):
    from src import registry
    monkeypatch.setattr(registry, "ROOT", tmp_path)
    v1 = registry.save_version({"m": 1}, {"xgb": 1.0}, reason="init")
    v2 = registry.save_version({"m": 1}, {"xgb": 2.0}, reason="recal", parent=v1)
    _, meta = registry.load()
    assert (v1, v2) == ("v001", "v002") and meta["parent"] == "v001"
    assert meta["sigma"]["xgb"] == 2.0 and len(registry.history()) == 2
