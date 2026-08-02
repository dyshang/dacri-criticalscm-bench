"""Intrinsic graph-recovery metrics (§5.2, §8.4)."""
from __future__ import annotations

from dacri.bench import TemporalDAG

from .base import DiscoveredGraph


def _true_pairs(g: TemporalDAG) -> set[tuple[str, str]]:
    return {(e.src, e.dst) for e in g.edges}


def _true_lag_map(g: TemporalDAG) -> dict[tuple[str, str], float]:
    return {(e.src, e.dst): e.lag.expected() for e in g.edges}


def structural_hamming_distance(g_pred: DiscoveredGraph, g_true: TemporalDAG) -> int:
    """SHD ignoring lag — count of (src, dst) pairs in symmetric difference."""
    pred = g_pred.edges_as_pairs()
    truth = _true_pairs(g_true)
    return len(pred ^ truth)


def edge_precision_recall_f1(
    g_pred: DiscoveredGraph, g_true: TemporalDAG
) -> dict[str, float]:
    pred = g_pred.edges_as_pairs()
    truth = _true_pairs(g_true)
    tp = len(pred & truth)
    fp = len(pred - truth)
    fn = len(truth - pred)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def lag_alignment_accuracy(
    g_pred: DiscoveredGraph, g_true: TemporalDAG, tolerance: int = 1
) -> float:
    """Fraction of true edges whose predicted lag falls within `tolerance` of the true expected lag."""
    truth = _true_lag_map(g_true)
    pred_lags = g_pred.lag_map()
    if not truth:
        return float("nan")
    correct = 0
    for pair, exp_lag in truth.items():
        if pair in pred_lags:
            if any(abs(pl - exp_lag) <= tolerance for pl in pred_lags[pair]):
                correct += 1
    return correct / len(truth)


def top_k_edge_precision(
    g_pred: DiscoveredGraph, g_true: TemporalDAG, k: int
) -> float:
    """Top-k edges by score: fraction whose (src, dst) appears in the true graph."""
    truth = _true_pairs(g_true)
    ranked = sorted(g_pred.edges, key=lambda e: -e.score)[:k]
    if not ranked:
        return 0.0
    hits = sum(1 for e in ranked if (e.src, e.dst) in truth)
    return hits / len(ranked)
