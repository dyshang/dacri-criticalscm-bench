"""Critical Materials archetype (§7.3) — cobalt as the representative commodity."""
from __future__ import annotations

from dacri.bench import Edge, LagDistribution, TemporalDAG


NODES = [
    "refined_material_demand",
    "refined_material_availability",
    "stockpile_buffer",
    "recycler_recovery_yield",
    "refining_purity_rate",
    "allocation_shortfall",
    "end_use_criticality",
    "apparent_consumption",
    "net_import_reliance",
]


def _u(lo: int, hi: int) -> LagDistribution:
    return LagDistribution("uniform", {"low": lo, "high": hi})


def _c(v: int) -> LagDistribution:
    return LagDistribution("constant", {"value": v})


def build_dag() -> TemporalDAG:
    edges = [
        # refining + recycling + imports → availability
        Edge("refining_purity_rate", "refined_material_availability", weight=0.55, lag=_u(4, 8)),
        Edge("recycler_recovery_yield", "refined_material_availability", weight=0.30, lag=_c(4)),
        Edge("net_import_reliance", "refined_material_availability", weight=-0.30, lag=_c(1)),
        # availability + consumption → buffer
        Edge("refined_material_availability", "stockpile_buffer", weight=0.50, lag=_c(1)),
        Edge("apparent_consumption", "stockpile_buffer", weight=-0.40, lag=_c(1)),
        # demand → consumption
        Edge("refined_material_demand", "apparent_consumption", weight=0.55, lag=_c(1)),
        # allocation shortfall
        Edge("refined_material_demand", "allocation_shortfall", weight=0.45, lag=_c(1)),
        Edge("stockpile_buffer", "allocation_shortfall", weight=-0.50, lag=_u(2, 4)),
        Edge("end_use_criticality", "allocation_shortfall", weight=0.25, lag=_c(1)),
    ]
    return TemporalDAG(
        archetype="CM",
        nodes=list(NODES),
        edges=edges,
        time_unit="week",
        ar_order=4,
        seasonal_period=52,
    )


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "configs/dag_cm.json"
    build_dag().to_json(out)
    print(f"wrote {out}")
