"""Archetype DAG builder tests (§7.1–§7.5)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from dacri.archetypes import (
    build_di,
    build_se,
    build_cm,
    pharma_mapping,
    energy_mapping,
)
from dacri.bench import TemporalDAG


SEVEN_SCHEMA_DIMS = {
    "demand",
    "supply",
    "inventory",
    "lifecycle",
    "quality",
    "service_risk",
    "criticality",
}


@pytest.mark.parametrize("builder,n_nodes,n_edges,unit,ar", [
    (build_di, 12, 12, "day", 7),
    (build_se, 10, 9, "day", 4),
    (build_cm, 9, 9, "week", 4),
])
def test_dag_shape(builder, n_nodes, n_edges, unit, ar) -> None:
    g = builder()
    assert len(g.nodes) == n_nodes
    assert len(g.edges) == n_edges
    assert g.time_unit == unit
    assert g.ar_order == ar
    # acyclic
    g.topo_sort()


@pytest.mark.parametrize("builder", [build_di, build_se, build_cm])
def test_dag_edges_reference_known_nodes(builder) -> None:
    g = builder()
    node_set = set(g.nodes)
    for e in g.edges:
        assert e.src in node_set, f"edge src missing: {e.src}"
        assert e.dst in node_set, f"edge dst missing: {e.dst}"


@pytest.mark.parametrize("builder", [build_di, build_se, build_cm])
def test_dag_json_roundtrip(builder) -> None:
    g = builder()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dag.json"
        g.to_json(path)
        g2 = TemporalDAG.from_json(path)
    assert g2.archetype == g.archetype
    assert g2.nodes == g.nodes
    assert len(g2.edges) == len(g.edges)
    assert g2.ar_order == g.ar_order


def test_di_two_stage_topology() -> None:
    g = build_di()
    # downtime risk is the service-risk leaf
    ancestors = g.ancestors("downtime_risk")
    assert "spare_buffer_level" in ancestors
    assert "recycler_recovery_yield" in ancestors
    assert "drive_failure_rate" in ancestors


def test_se_inventory_path() -> None:
    g = build_se()
    ancestors = g.ancestors("production_delay")
    assert "component_inventory" in ancestors
    assert "quality_hold_rate" in ancestors
    assert "rework_yield" in ancestors


def test_cm_long_lag_path() -> None:
    g = build_cm()
    ancestors = g.ancestors("allocation_shortfall")
    assert "refining_purity_rate" in ancestors
    assert "stockpile_buffer" in ancestors


@pytest.mark.parametrize("mapping_fn", [pharma_mapping, energy_mapping])
def test_illustrative_schema_completeness(mapping_fn) -> None:
    m = mapping_fn()
    assert set(m.keys()) == SEVEN_SCHEMA_DIMS
    for _k, v in m.items():
        assert isinstance(v, str) and len(v) > 0
