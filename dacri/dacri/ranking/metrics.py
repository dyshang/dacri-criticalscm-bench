"""Ranking metrics: Top-k precision, NDCG@k, total downstream loss avoided (§5.3, §8.5)."""
from __future__ import annotations

import numpy as np


def top_k_precision(
    ranked_candidates: list[str], true_root_cause: str, k: int
) -> float:
    """1 if `true_root_cause` is in the top-k, else 0 (per-event indicator)."""
    return 1.0 if true_root_cause in ranked_candidates[:k] else 0.0


def ndcg_at_k(
    ranked_candidates: list[str],
    relevance_by_candidate: dict[str, float],
    k: int,
) -> float:
    """NDCG@k with graded relevance from `relevance_by_candidate` (=Y_{i,e})."""
    gains = np.array(
        [max(relevance_by_candidate.get(c, 0.0), 0.0) for c in ranked_candidates[:k]],
        dtype=float,
    )
    discounts = 1.0 / np.log2(np.arange(2, 2 + len(gains)))
    dcg = float((gains * discounts).sum())
    ideal_gains = np.sort(
        [max(v, 0.0) for v in relevance_by_candidate.values()]
    )[::-1][:k]
    ideal_gains = np.asarray(ideal_gains, dtype=float)
    if ideal_gains.size < gains.size:
        ideal_gains = np.pad(ideal_gains, (0, gains.size - ideal_gains.size))
    idcg = float((ideal_gains * discounts[: ideal_gains.size]).sum())
    return dcg / idcg if idcg > 0 else 0.0


def total_loss_avoided(
    ranked_candidates: list[str],
    relevance_by_candidate: dict[str, float],
    no_action_loss: float | None = None,
) -> float:
    """Normalized loss avoided by intervening on the top-ranked candidate."""
    if not ranked_candidates:
        return 0.0
    top = ranked_candidates[0]
    avoided = max(relevance_by_candidate.get(top, 0.0), 0.0)
    if no_action_loss is None or no_action_loss <= 0:
        return float(avoided)
    return float(avoided / no_action_loss)
