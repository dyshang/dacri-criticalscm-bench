"""Lightweight DYNOTEARS-style L1-regularized lagged VAR (§5.2 sensitivity check).

This is a simplified reimplementation: lag matrices W_1,…,W_p are recovered by
per-target Lasso regression. The instantaneous DAG constraint of the original
DYNOTEARS is dropped (we only model lagged influences), which is appropriate when
the bench enforces ``lag ≥ 1`` for all edges (§6).
"""
from __future__ import annotations

import numpy as np

from .base import CausalDiscovery, DiscoveredEdge, DiscoveredGraph


class DYNOTEARSDiscovery(CausalDiscovery):
    name = "dynotears"

    def __init__(self, max_lag: int = 4, alpha: float = 0.05, threshold: float = 0.05) -> None:
        self.max_lag = max_lag
        self.alpha = alpha
        self.threshold = threshold

    def fit(
        self, x: np.ndarray, node_names: list[str], max_lag: int | None = None
    ) -> DiscoveredGraph:
        from sklearn.linear_model import Lasso

        max_lag = max_lag or self.max_lag
        T, d = x.shape
        if T <= max_lag + 1:
            return DiscoveredGraph(nodes=list(node_names), edges=[], method=self.name)
        # design matrix: stack lagged copies [x[t-1], ..., x[t-max_lag]] → shape [T-max_lag, d*max_lag]
        Y = x[max_lag:]
        X = np.concatenate([x[max_lag - k : T - k] for k in range(1, max_lag + 1)], axis=1)
        X_std = (X - X.mean(0)) / (X.std(0) + 1e-9)
        Y_std = (Y - Y.mean(0)) / (Y.std(0) + 1e-9)

        edges: list[DiscoveredEdge] = []
        for j in range(d):
            lasso = Lasso(alpha=self.alpha, max_iter=5000).fit(X_std, Y_std[:, j])
            coefs = lasso.coef_.reshape(max_lag, d)
            for k in range(max_lag):
                for i in range(d):
                    c = float(coefs[k, i])
                    if abs(c) > self.threshold:
                        edges.append(
                            DiscoveredEdge(
                                src=node_names[i],
                                dst=node_names[j],
                                lag=k + 1,
                                score=abs(c),
                            )
                        )
        return DiscoveredGraph(nodes=list(node_names), edges=edges, method=self.name)
