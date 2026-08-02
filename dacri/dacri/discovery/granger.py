"""Pairwise Granger causality (§5.2 interpretable lower bound)."""
from __future__ import annotations

import warnings

import numpy as np

from .base import CausalDiscovery, DiscoveredEdge, DiscoveredGraph


class GrangerDiscovery(CausalDiscovery):
    name = "granger"

    def __init__(self, max_lag: int = 7, alpha: float = 0.05) -> None:
        self.max_lag = max_lag
        self.alpha = alpha

    def fit(
        self, x: np.ndarray, node_names: list[str], max_lag: int | None = None
    ) -> DiscoveredGraph:
        from statsmodels.tsa.stattools import grangercausalitytests

        max_lag = max_lag or self.max_lag
        d = x.shape[1]
        edges: list[DiscoveredEdge] = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(d):
                for j in range(d):
                    if i == j:
                        continue
                    pair = np.column_stack([x[:, j], x[:, i]])
                    try:
                        res = grangercausalitytests(pair, maxlag=max_lag, verbose=False)
                    except Exception:
                        continue
                    best_lag, best_p = None, 1.0
                    for lag in range(1, max_lag + 1):
                        p = float(res[lag][0]["ssr_ftest"][1])
                        if np.isfinite(p) and p < best_p:
                            best_p = p
                            best_lag = lag
                    if best_lag is not None and best_p < self.alpha:
                        edges.append(
                            DiscoveredEdge(
                                src=node_names[i],
                                dst=node_names[j],
                                lag=best_lag,
                                score=float(1.0 - best_p),
                            )
                        )
        return DiscoveredGraph(nodes=list(node_names), edges=edges, method=self.name)
