"""Digital Infrastructure Hardware Lifecycle archetype (§7.1)."""
from __future__ import annotations

from dacri.bench import Edge, LagDistribution, TemporalDAG


NODES = [
    "drive_failure_rate",
    "repair_demand",
    "spare_availability",
    "spare_buffer_level",
    "recycler_recovery_yield",
    "rework_throughput",
    "supplier_lead_time",
    "quality_hold_rate",
    "downtime_risk",
    "asset_priority",
    "fleet_utilization",
    "reverse_logistics_inflow",
]


def _u(lo: int, hi: int) -> LagDistribution:
    return LagDistribution("uniform", {"low": lo, "high": hi})


def _c(v: int) -> LagDistribution:
    return LagDistribution("constant", {"value": v})


def build_dag() -> TemporalDAG:
    edges = [
        # quality + utilization → failure
        Edge("quality_hold_rate", "drive_failure_rate", weight=0.30, lag=_c(1)),
        Edge("fleet_utilization", "drive_failure_rate", weight=0.25, lag=_c(7)),
        # failures drive repair demand
        Edge("drive_failure_rate", "repair_demand", weight=0.60, lag=_c(1)),
        # supply-side and lifecycle nodes feed the spare buffer
        Edge("supplier_lead_time", "spare_availability", weight=-0.50, lag=_c(3)),
        Edge("reverse_logistics_inflow", "recycler_recovery_yield", weight=0.50, lag=_c(1)),
        Edge("recycler_recovery_yield", "spare_buffer_level", weight=0.50, lag=_u(7, 14)),
        Edge("rework_throughput", "spare_buffer_level", weight=0.40, lag=_c(5)),
        Edge("spare_availability", "spare_buffer_level", weight=0.45, lag=_c(1)),
        Edge("repair_demand", "spare_buffer_level", weight=-0.40, lag=_c(1)),
        # service risk
        Edge("spare_buffer_level", "downtime_risk", weight=-0.55, lag=_u(1, 3)),
        Edge("fleet_utilization", "downtime_risk", weight=0.35, lag=_c(1)),
        Edge("asset_priority", "downtime_risk", weight=0.30, lag=_c(1)),
    ]
    return TemporalDAG(
        archetype="DI",
        nodes=list(NODES),
        edges=edges,
        time_unit="day",
        ar_order=7,
        seasonal_period=7,
    )


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "configs/dag_di.json"
    build_dag().to_json(out)
    print(f"wrote {out}")
