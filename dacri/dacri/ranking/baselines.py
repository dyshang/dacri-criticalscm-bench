"""Non-learned ranker baselines (§5.3)."""
from __future__ import annotations

import numpy as np

from dacri.bench import TemporalDAG

from .features import FEATURE_NAMES


def _rank_by_column(feature_matrix: np.ndarray, candidates: list[str], col: int) -> list[str]:
    if feature_matrix.size == 0:
        return list(candidates)
    order = np.argsort(-feature_matrix[:, col])
    return [candidates[i] for i in order]


class SeverityOnlyRanker:
    name = "severity_only"

    def fit(self, *args, **kwargs) -> "SeverityOnlyRanker":
        return self

    def rank(self, feature_matrix: np.ndarray, candidate_names: list[str]) -> list[str]:
        return _rank_by_column(feature_matrix, candidate_names, FEATURE_NAMES.index("severity"))


class CorrelationOnlyRanker:
    name = "correlation_only"

    def fit(self, *args, **kwargs) -> "CorrelationOnlyRanker":
        return self

    def rank(self, feature_matrix: np.ndarray, candidate_names: list[str]) -> list[str]:
        return _rank_by_column(
            feature_matrix, candidate_names, FEATURE_NAMES.index("causal_strength")
        )


class EqualWeightRanker:
    name = "equal_weight"

    def fit(self, *args, **kwargs) -> "EqualWeightRanker":
        return self

    def rank(self, feature_matrix: np.ndarray, candidate_names: list[str]) -> list[str]:
        if feature_matrix.size == 0:
            return list(candidate_names)
        cols = feature_matrix.copy()
        cols = (cols - cols.mean(axis=0)) / (cols.std(axis=0) + 1e-9)
        scores = cols.mean(axis=1)
        order = np.argsort(-scores)
        return [candidate_names[i] for i in order]


class ConstantBufferRanker:
    """Always rank a fixed inventory/buffer node first (rest by severity).

    This is the strongest naive baseline for CriticalSCM-Bench: the buffer node is
    the strongest direct driver of each archetype's loss sink, so under unweighted
    Y it is the optimal intervention in essentially every episode. Including it makes
    explicit how much of any ranker's loss avoided is recoverable by a constant policy
    that ignores per-episode evidence; a learned ranker must beat it to demonstrate
    that decision-aware ranking adds value beyond naming the structural leverage point.

    NOTE this is a *domain-informed oracle* baseline, not a one-line rule: it is
    constructed with the archetype's loss-driving buffer node supplied a priori
    (`buffer_node`). Its strength therefore encodes a domain prior. The learned
    ranker receives no such prior and must discover the leverage node from per-episode
    features; that the two reach equal loss avoided is the point, not a tie to dismiss.
    """

    name = "constant_buffer"

    def __init__(self, buffer_node: str) -> None:
        self.buffer_node = buffer_node

    def fit(self, *args, **kwargs) -> "ConstantBufferRanker":
        return self

    def rank(self, feature_matrix: np.ndarray, candidate_names: list[str]) -> list[str]:
        if feature_matrix.size == 0:
            return list(candidate_names)
        sev_idx = FEATURE_NAMES.index("severity")
        sev_col = feature_matrix[:, sev_idx]
        is_buffer = np.array([1 if c == self.buffer_node else 0 for c in candidate_names])
        # primary key: buffer node first, secondary: severity (descending)
        order = np.lexsort((-sev_col, -is_buffer))
        return [candidate_names[i] for i in order]


class TrainSelectedStaticRanker:
    """Select one fixed intervention from the training set, then reuse it.

    This baseline represents an experienced operator who has historical
    benchmark feedback and knows which node has the best average net value, but
    does not adapt to episode-specific evidence at test time.
    """

    name = "train_selected_static"

    def __init__(self) -> None:
        self.selected_node: str | None = None

    def fit(self, train_data=None, *args, **kwargs) -> "TrainSelectedStaticRanker":
        if not train_data:
            return self
        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        for dp in train_data:
            for candidate, y in zip(dp.candidates, dp.y_labels, strict=True):
                totals[candidate] = totals.get(candidate, 0.0) + float(y)
                counts[candidate] = counts.get(candidate, 0) + 1
        if totals:
            self.selected_node = max(totals, key=lambda n: totals[n] / counts[n])
        return self

    def rank(self, feature_matrix: np.ndarray, candidate_names: list[str]) -> list[str]:
        if feature_matrix.size == 0:
            return list(candidate_names)
        sev_idx = FEATURE_NAMES.index("severity")
        sev_col = feature_matrix[:, sev_idx]
        is_selected = np.array(
            [1 if c == self.selected_node else 0 for c in candidate_names]
        )
        order = np.lexsort((-sev_col, -is_selected))
        return [candidate_names[i] for i in order]


class TrueRootRanker:
    """Oracle reference that acts on the injected root cause when available."""

    name = "true_root"

    def fit(self, *args, **kwargs) -> "TrueRootRanker":
        return self

    def rank_episode(self, dp) -> list[str]:
        if dp.feature_matrix.size == 0:
            return list(dp.candidates)
        sev_idx = FEATURE_NAMES.index("severity")
        sev_col = dp.feature_matrix[:, sev_idx]
        is_root = np.array([1 if c == dp.true_root else 0 for c in dp.candidates])
        order = np.lexsort((-sev_col, -is_root))
        return [dp.candidates[i] for i in order]


class HumanRuleRanker:
    """Rank by topological distance from the service-risk node (deeper ancestor = higher priority).

    This encodes a common practitioner heuristic: stabilize upstream rather than
    closer-to-service nodes because upstream interventions have more downstream
    leverage. Ties broken by anomaly severity.
    """

    name = "human_rule"

    def __init__(self, dag: TemporalDAG | None = None, target_node: str | None = None) -> None:
        self.dag = dag
        self.target_node = target_node
        self._depths: dict[str, int] = {}

    def fit(
        self,
        dag: TemporalDAG | None = None,
        target_node: str | None = None,
        *args,
        **kwargs,
    ) -> "HumanRuleRanker":
        if dag is not None:
            self.dag = dag
        if target_node is not None:
            self.target_node = target_node
        self._depths = self._compute_depths()
        return self

    def _compute_depths(self) -> dict[str, int]:
        if self.dag is None or self.target_node is None:
            return {}
        depth = {self.target_node: 0}
        queue = [self.target_node]
        while queue:
            cur = queue.pop(0)
            for e in self.dag.parents(cur):
                if e.src not in depth:
                    depth[e.src] = depth[cur] + 1
                    queue.append(e.src)
        return depth

    def rank(self, feature_matrix: np.ndarray, candidate_names: list[str]) -> list[str]:
        if feature_matrix.size == 0:
            return list(candidate_names)
        sev_idx = FEATURE_NAMES.index("severity")
        sev_col = feature_matrix[:, sev_idx]
        depth_col = np.array([self._depths.get(c, 0) for c in candidate_names])
        # primary key: depth (descending), secondary: severity (descending)
        order = np.lexsort((-sev_col, -depth_col))
        return [candidate_names[i] for i in order]
