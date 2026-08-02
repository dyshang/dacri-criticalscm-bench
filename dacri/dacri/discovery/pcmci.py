"""PCMCI / PCMCI+ via tigramite (§5.2 primary discovery method)."""
from __future__ import annotations

import numpy as np

from .base import CausalDiscovery, DiscoveredEdge, DiscoveredGraph


class PCMCIDiscovery(CausalDiscovery):
    name = "pcmci"

    def __init__(self, max_lag: int = 7, pc_alpha: float = 0.05, use_pcmci_plus: bool = False) -> None:
        self.max_lag = max_lag
        self.pc_alpha = pc_alpha
        self.use_pcmci_plus = use_pcmci_plus

    def fit(
        self, x: np.ndarray, node_names: list[str], max_lag: int | None = None
    ) -> DiscoveredGraph:
        from tigramite import data_processing as pp
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.pcmci import PCMCI

        max_lag = max_lag or self.max_lag
        dataframe = pp.DataFrame(x.astype(float), var_names=list(node_names))
        pcmci = PCMCI(dataframe=dataframe, cond_ind_test=ParCorr(), verbosity=0)
        runner = pcmci.run_pcmciplus if self.use_pcmci_plus else pcmci.run_pcmci
        results = runner(tau_min=1, tau_max=max_lag, pc_alpha=self.pc_alpha)

        p_matrix = results["p_matrix"]  # [N, N, tau_max+1]
        val_matrix = results["val_matrix"]
        n = len(node_names)
        edges: list[DiscoveredEdge] = []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                best_lag, best_p, best_val = None, 1.0, 0.0
                for tau in range(1, max_lag + 1):
                    p = float(p_matrix[i, j, tau])
                    v = float(val_matrix[i, j, tau])
                    if np.isfinite(p) and p < best_p:
                        best_p, best_lag, best_val = p, tau, v
                if best_lag is not None and best_p < self.pc_alpha:
                    edges.append(
                        DiscoveredEdge(
                            src=node_names[i],
                            dst=node_names[j],
                            lag=best_lag,
                            score=abs(best_val),
                        )
                    )
        return DiscoveredGraph(nodes=list(node_names), edges=edges, method=self.name)
