"""Lead-time metric: gap between detection and ground-truth event."""
from __future__ import annotations

import numpy as np


def first_crossing(scores: np.ndarray, threshold: float, after: int = 0) -> int | None:
    """First index t >= after where scores[t] >= threshold, else None."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1:
        raise ValueError(f"expected 1-d scores, got shape {scores.shape}")
    if after < 0:
        raise ValueError("after must be non-negative")
    above = np.where(scores[after:] >= threshold)[0]
    return int(above[0] + after) if above.size else None


def lead_time(detection_t: int | None, event_t: int) -> float:
    """event_t - detection_t. nan if no detection. negative if late."""
    if detection_t is None:
        return float("nan")
    return float(event_t - detection_t)
