"""Point-level and window-level evaluation against NAB labels."""
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score


def point_metrics(y_true, flagged) -> dict:
    return {
        "precision": precision_score(y_true, flagged, zero_division=0),
        "recall": recall_score(y_true, flagged, zero_division=0),
        "f1": f1_score(y_true, flagged, zero_division=0),
    }


def window_metrics(index, flagged, windows) -> dict:
    """A window counts as detected if any alarm falls inside it.
    Alarms outside every window are counted as false alarms (in hours)."""
    flagged = np.asarray(flagged, dtype=bool)
    in_window = np.zeros(len(index), dtype=bool)
    detected = 0
    for start, end in windows:
        m = (index >= start) & (index <= end)
        in_window |= m
        if m.any() and flagged[m].any():
            detected += 1
    covered = sum(((index >= s) & (index <= e)).any() for s, e in windows)
    return {"windows_detected": f"{detected}/{covered}",
            "false_alarm_hours": int((flagged & ~in_window).sum())}
