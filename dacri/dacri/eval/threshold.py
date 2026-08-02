"""Detector threshold calibration to a fixed false-alarm budget (§5.1, §8.1)."""
from __future__ import annotations

import numpy as np


def _count_crossings(scores: np.ndarray, threshold: float, refractory: int = 1) -> int:
    """Count up-crossings of `threshold`, ignoring re-crossings within `refractory` steps."""
    if refractory < 1:
        raise ValueError("refractory must be at least 1")
    above = scores >= threshold
    if not above.any():
        return 0
    diffs = np.diff(above.astype(int))
    onsets = np.where(diffs == 1)[0] + 1
    if above[0]:
        onsets = np.r_[0, onsets]
    if refractory <= 1:
        return int(onsets.size)
    kept = []
    last = -refractory
    for t in onsets:
        if t - last >= refractory:
            kept.append(t)
            last = t
    return len(kept)


def calibrate_threshold(
    clean_scores: np.ndarray,
    far_per_month: float,
    steps_per_month: int,
    refractory: int = 1,
) -> float:
    """Pick the smallest threshold whose crossing rate on clean data ≤ far_per_month."""
    clean_scores = np.asarray(clean_scores, dtype=float)
    if not clean_scores.size:
        raise ValueError("empty clean scores")
    if far_per_month < 0:
        raise ValueError("far_per_month must be non-negative")
    if steps_per_month <= 0:
        raise ValueError("steps_per_month must be positive")
    n = clean_scores.size
    months = max(n / steps_per_month, 1e-9)
    target_crossings = max(0, int(far_per_month * months))
    candidates = np.unique(np.sort(clean_scores))[::-1]
    for t in candidates:
        if _count_crossings(clean_scores, float(t), refractory=refractory) <= target_crossings:
            return float(t)
    return float(candidates[-1])


def calibrate_threshold_quantile(clean_scores: np.ndarray, far_quantile: float) -> float:
    """Simple quantile threshold (no refractory awareness)."""
    clean_scores = np.asarray(clean_scores, dtype=float)
    if not clean_scores.size:
        raise ValueError("empty clean scores")
    if not 0.0 <= far_quantile <= 1.0:
        raise ValueError("far_quantile must be in [0, 1]")
    return float(np.quantile(clean_scores, 1.0 - far_quantile))


def count_threshold_crossings(scores: np.ndarray, threshold: float, refractory: int = 1) -> int:
    """Public alias of the internal crossing counter."""
    return _count_crossings(np.asarray(scores, dtype=float), float(threshold), refractory=refractory)
