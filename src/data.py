"""Load the NAB machine-temperature series and its labeled anomaly windows."""
import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SERIES = "machine_temperature_system_failure.csv"
LABEL_KEY = f"realKnownCause/{SERIES}"


def load_series(freq: str = "1h") -> pd.Series:
    """Read the raw 5-minute series and resample it to a regular grid."""
    df = pd.read_csv(DATA_DIR / SERIES, parse_dates=["timestamp"])
    s = df.set_index("timestamp")["value"].sort_index()
    return s.resample(freq).mean().interpolate(limit=3)


def load_windows() -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    with open(DATA_DIR / "combined_windows.json") as f:
        raw = json.load(f)[LABEL_KEY]
    return [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in raw]


def label_points(index: pd.DatetimeIndex, windows) -> pd.Series:
    """1 if the timestamp falls inside a labeled anomaly window, else 0."""
    y = pd.Series(0, index=index)
    for start, end in windows:
        y[(index >= start) & (index <= end)] = 1
    return y
