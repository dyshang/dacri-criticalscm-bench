"""Event-level detection metrics (§8.3)."""
from __future__ import annotations

from typing import Iterable

import numpy as np


def _match_events(
    detections: np.ndarray, events: list[int], tolerance: int
) -> tuple[int, int, int]:
    """TP/FP/FN with `tolerance` window. Each event matches at most one detection."""
    tp = 0
    matched: set[int] = set()
    for ev in events:
        nearby = detections[(detections >= ev - tolerance) & (detections <= ev + tolerance)]
        nearby = [d for d in nearby.tolist() if d not in matched]
        if nearby:
            tp += 1
            matched.add(nearby[0])
    fp = len(detections) - tp
    fn = len(events) - tp
    return tp, fp, fn


def event_precision_recall_f1(
    scores: np.ndarray,
    threshold: float,
    events: Iterable[int],
    tolerance: int = 5,
) -> dict[str, float]:
    """Detection-vs-event matching with a temporal tolerance window."""
    if scores.size == 0:
        raise ValueError("scores must be non-empty")
    above = scores >= threshold
    diffs = np.diff(above.astype(int))
    onsets = np.where(diffs == 1)[0] + 1
    if above[0]:
        onsets = np.r_[0, onsets]
    tp, fp, fn = _match_events(onsets, list(events), tolerance)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def auprc_at_operating(
    scores: np.ndarray,
    events: Iterable[int],
    tolerance: int = 5,
    n_thresholds: int = 200,
) -> float:
    """Average precision approximation by sweeping thresholds over score quantiles."""
    qs = np.linspace(0.0, 1.0, n_thresholds, endpoint=False)
    thresholds = np.quantile(scores, 1.0 - qs)
    ps, rs = [], []
    for t in thresholds:
        m = event_precision_recall_f1(scores, float(t), events, tolerance=tolerance)
        ps.append(m["precision"])
        rs.append(m["recall"])
    ps = np.asarray(ps)
    rs = np.asarray(rs)
    order = np.argsort(rs)
    rs = rs[order]
    ps = ps[order]
    if len(rs) < 2:
        return float(ps.mean() if len(ps) else 0.0)
    # np.trapezoid was introduced in NumPy 2.0; fall back to np.trapz for 1.x.
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(ps, rs))
    return float(np.trapz(ps, rs))  # type: ignore[attr-defined]
