"""Lagged dependency graph estimation (§5.2, §8.4)."""

from typing import Literal

from .base import CausalDiscovery, DiscoveredEdge, DiscoveredGraph
from .granger import GrangerDiscovery
from .pcmci import PCMCIDiscovery
from .dynotears import DYNOTEARSDiscovery
from .metrics import (
    structural_hamming_distance,
    edge_precision_recall_f1,
    lag_alignment_accuracy,
    top_k_edge_precision,
)


def discovered_to_temporal_dag(
    g_hat: DiscoveredGraph,
    archetype: str,
    time_unit: Literal["day", "week"] = "day",
    ar_order: int = 4,
    nodes: list[str] | None = None,
):
    """Convert a DiscoveredGraph to a TemporalDAG (for use as candidate_graph).

    The resulting object is *not guaranteed acyclic* since discovery can produce
    cycles; only call `ancestors`/`children`, never `topo_sort`.
    """
    from dacri.bench import Edge, LagDistribution, TemporalDAG

    nodes = nodes or list(g_hat.nodes)
    edges = [
        Edge(
            src=e.src,
            dst=e.dst,
            weight=float(e.score),
            lag=LagDistribution("constant", {"value": int(max(1, e.lag))}),
        )
        for e in g_hat.edges
        if e.src in nodes and e.dst in nodes
    ]
    return TemporalDAG(
        archetype=archetype,
        nodes=list(nodes),
        edges=edges,
        time_unit=time_unit,
        ar_order=ar_order,
    )

__all__ = [
    "CausalDiscovery",
    "DiscoveredEdge",
    "DiscoveredGraph",
    "GrangerDiscovery",
    "PCMCIDiscovery",
    "DYNOTEARSDiscovery",
    "structural_hamming_distance",
    "edge_precision_recall_f1",
    "lag_alignment_accuracy",
    "top_k_edge_precision",
    "discovered_to_temporal_dag",
]


def available_discovery() -> dict[str, type]:
    return {
        "granger": GrangerDiscovery,
        "pcmci": PCMCIDiscovery,
        "dynotears": DYNOTEARSDiscovery,
    }
