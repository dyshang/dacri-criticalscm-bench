"""Smoke tests for lagged dependency graph estimation (§8.4)."""
from __future__ import annotations

import numpy as np
import pytest

from dacri.archetypes import build_di
from dacri.bench import ARSimulator, Edge, LagDistribution, TemporalDAG
from dacri.bench.generator import NodeCalibration
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.discovery import (
    DYNOTEARSDiscovery,
    GrangerDiscovery,
    PCMCIDiscovery,
    edge_precision_recall_f1,
    lag_alignment_accuracy,
    structural_hamming_distance,
    top_k_edge_precision,
)


def _three_node_dag():
    g = TemporalDAG(
        archetype="T",
        nodes=["a", "b", "c"],
        edges=[
            Edge("a", "b", 0.6, LagDistribution("constant", {"value": 2})),
            Edge("b", "c", 0.5, LagDistribution("constant", {"value": 1})),
        ],
        time_unit="day",
        ar_order=2,
    )
    cal = {
        "a": NodeCalibration("a", 10.0, 1.0, [0.4, 0.0]),
        "b": NodeCalibration("b", 5.0, 0.5, [0.3, 0.0]),
        "c": NodeCalibration("c", 2.0, 0.2, [0.2, 0.0]),
    }
    return g, cal


def _trajectory(g, cal, n=500, seed=0):
    return ARSimulator(g, cal, seed=seed).simulate(n).values


def test_metrics_on_perfect_recovery() -> None:
    from dacri.discovery import DiscoveredGraph, DiscoveredEdge
    g_true, _ = _three_node_dag()
    g_perfect = DiscoveredGraph(
        nodes=list(g_true.nodes),
        edges=[
            DiscoveredEdge("a", "b", 2, 0.9),
            DiscoveredEdge("b", "c", 1, 0.8),
        ],
    )
    assert structural_hamming_distance(g_perfect, g_true) == 0
    prf = edge_precision_recall_f1(g_perfect, g_true)
    assert prf["f1"] == 1.0
    assert lag_alignment_accuracy(g_perfect, g_true, tolerance=0) == 1.0
    assert top_k_edge_precision(g_perfect, g_true, k=5) == 1.0


def test_granger_recovers_simple_path() -> None:
    g, cal = _three_node_dag()
    x = _trajectory(g, cal, n=600, seed=1)
    g_hat = GrangerDiscovery(max_lag=4).fit(x, g.nodes)
    pairs = g_hat.edges_as_pairs()
    # at minimum, the direct edges should be flagged
    assert ("a", "b") in pairs or ("b", "c") in pairs


def test_dynotears_recovers_simple_path() -> None:
    g, cal = _three_node_dag()
    x = _trajectory(g, cal, n=600, seed=2)
    g_hat = DYNOTEARSDiscovery(max_lag=4, alpha=0.01).fit(x, g.nodes)
    pairs = g_hat.edges_as_pairs()
    assert ("a", "b") in pairs or ("b", "c") in pairs


@pytest.mark.slow
def test_pcmci_recovers_simple_path() -> None:
    g, cal = _three_node_dag()
    x = _trajectory(g, cal, n=600, seed=3)
    g_hat = PCMCIDiscovery(max_lag=4).fit(x, g.nodes)
    assert len(g_hat.edges) >= 1


def test_discovery_returns_well_formed_graph_on_di() -> None:
    dag = build_di()
    cal = di_cal(dag)
    x = ARSimulator(dag, cal, seed=0).simulate(200).values
    g_hat = DYNOTEARSDiscovery(max_lag=4).fit(x, dag.nodes)
    assert set(n for n in g_hat.nodes) == set(dag.nodes)
    prf = edge_precision_recall_f1(g_hat, dag)
    assert 0.0 <= prf["f1"] <= 1.0
