"""Causal discovery interface and discovered-graph dataclasses."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DiscoveredEdge:
    src: str
    dst: str
    lag: int
    score: float  # higher = stronger evidence (1 - p-value, |coef|, partial corr, ...)


@dataclass
class DiscoveredGraph:
    nodes: list[str]
    edges: list[DiscoveredEdge]
    method: str = ""

    def edges_as_pairs(self) -> set[tuple[str, str]]:
        return {(e.src, e.dst) for e in self.edges}

    def lag_map(self) -> dict[tuple[str, str], list[int]]:
        out: dict[tuple[str, str], list[int]] = {}
        for e in self.edges:
            out.setdefault((e.src, e.dst), []).append(e.lag)
        return out


class CausalDiscovery(ABC):
    name: str = "abstract"

    @abstractmethod
    def fit(self, x: np.ndarray, node_names: list[str], max_lag: int | None = None) -> DiscoveredGraph:
        """Return a DiscoveredGraph over node_names with lagged directed edges."""
