"""Semiconductors and Advanced Electronics archetype (§7.2)."""
from __future__ import annotations

from dacri.bench import Edge, LagDistribution, TemporalDAG


NODES = [
    "production_yield",
    "quality_hold_rate",
    "rework_yield",
    "component_capacity",
    "component_inventory",
    "supplier_lead_time",
    "production_demand",
    "production_delay",
    "product_priority",
    "customer_allocation_pressure",
]


def _u(lo: int, hi: int) -> LagDistribution:
    return LagDistribution("uniform", {"low": lo, "high": hi})


def _c(v: int) -> LagDistribution:
    return LagDistribution("constant", {"value": v})


def build_dag() -> TemporalDAG:
    edges = [
        # process-side
        Edge("production_yield", "component_capacity", weight=0.45, lag=_c(1)),
        Edge("supplier_lead_time", "component_capacity", weight=-0.50, lag=_c(7)),
        Edge("quality_hold_rate", "component_inventory", weight=-0.45, lag=_u(3, 7)),
        Edge("rework_yield", "component_inventory", weight=0.40, lag=_u(5, 10)),
        Edge("component_capacity", "component_inventory", weight=0.50, lag=_c(1)),
        # demand path
        Edge("production_demand", "customer_allocation_pressure", weight=0.50, lag=_c(1)),
        # service risk
        Edge("component_inventory", "production_delay", weight=-0.55, lag=_u(2, 5)),
        Edge("customer_allocation_pressure", "production_delay", weight=0.35, lag=_c(1)),
        Edge("product_priority", "production_delay", weight=0.25, lag=_c(1)),
    ]
    return TemporalDAG(
        archetype="SE",
        nodes=list(NODES),
        edges=edges,
        time_unit="day",
        ar_order=4,
        seasonal_period=None,
    )


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "configs/dag_se.json"
    build_dag().to_json(out)
    print(f"wrote {out}")
