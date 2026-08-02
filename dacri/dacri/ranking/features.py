"""Feature extraction z_i(e) for the decision-aware ranker (§5.3)."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from dacri.bench import TemporalDAG


# Intervention-feasibility model (§5.4). A candidate that has already drifted far
# from its calibrated baseline by detection time is only partially recoverable, so
# the realized loss avoided by intervening on it is discounted. Feasibility is
# observable at decision time and varies per episode, so the highest-Y candidate is
# no longer a structural constant (the §6 buffer-node degeneracy).
#
# Choice of the two constants below (design parameters, not fitted):
#   ALPHA = 0.75 sets the recoverability slope: feasibility falls linearly with
#   the candidate's displacement in standard deviations, reaching the floor at
#   |dev| = (1 - FLOOR)/ALPHA = 1.2 sigma. A 1-sigma displacement therefore still
#   leaves 0.25 recoverability, a 0.67-sigma displacement leaves 0.5; this matches
#   the intuition that a KPI already >~1 sigma into a disruption is mostly
#   unrecoverable within the loss horizon. FLOOR = 0.1 keeps a fully-collapsed
#   node weakly recoverable, so feasibility itself never becomes exactly zero;
#   net labels can still be zero after intervention cost and clipping.
# These are domain-informed defaults, not fitted probabilities. The paper audits
# their effect under four paired attenuation/floor specifications and reports
# floor saturation separately; callers can override both values for sensitivity
# studies.
FEASIBILITY_ALPHA = 0.75  # feasibility lost per sigma of displacement
FEASIBILITY_FLOOR = 0.1   # a fully collapsed node is still 10% recoverable


def intervention_feasibility(
    level: float,
    mean: float,
    std: float,
    alpha: float = FEASIBILITY_ALPHA,
    floor: float = FEASIBILITY_FLOOR,
) -> float:
    """Recoverability of a candidate given its displacement from baseline at
    detection time.

    The v1 default is phi = clip(1 - 0.75 * |z|, 0.1, 1), where |z| is the
    candidate's calibrated baseline displacement in standard deviations. The
    alpha/floor arguments are exposed so scripts/13_feasibility_sensitivity.py
    can audit whether the paper's qualitative finding depends on that design
    choice. Used both as a ranker feature and as a Y-label weight so the decision
    is feature-observable rather than oracle-only.
    """
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    if not 0.0 <= floor <= 1.0:
        raise ValueError("floor must be in [0, 1]")
    dev_sigma = abs(level - mean) / (std + 1e-9)
    return float(np.clip(1.0 - alpha * dev_sigma, floor, 1.0))


# Schema-dimension mapping per archetype (§2). Maps node -> schema dim.
SCHEMA_DIMS = {
    "DI": {
        "repair_demand": "demand",
        "spare_availability": "supply",
        "supplier_lead_time": "supply",
        "spare_buffer_level": "inventory",
        "recycler_recovery_yield": "lifecycle",
        "rework_throughput": "lifecycle",
        "reverse_logistics_inflow": "lifecycle",
        "quality_hold_rate": "quality",
        "drive_failure_rate": "quality",
        "fleet_utilization": "quality",
        "downtime_risk": "service_risk",
        "asset_priority": "criticality",
    },
    "SE": {
        "production_demand": "demand",
        "customer_allocation_pressure": "demand",
        "component_capacity": "supply",
        "supplier_lead_time": "supply",
        "component_inventory": "inventory",
        "rework_yield": "lifecycle",
        "quality_hold_rate": "quality",
        "production_yield": "quality",
        "production_delay": "service_risk",
        "product_priority": "criticality",
    },
    "CM": {
        "refined_material_demand": "demand",
        "apparent_consumption": "demand",
        "refined_material_availability": "supply",
        "refining_purity_rate": "supply",
        "net_import_reliance": "supply",
        "stockpile_buffer": "inventory",
        "recycler_recovery_yield": "lifecycle",
        "allocation_shortfall": "service_risk",
        "end_use_criticality": "criticality",
    },
}

# Criticality of the **target** (service-risk) node — fixed at 1.0 for now.
TARGET_CRITICALITY = 1.0


FEATURE_NAMES = [
    "severity",
    "causal_strength",
    "edge_lag",
    "temporal_precedence",
    "lag_residual",
    "criticality_k",
    "lifecycle_feasibility_i",
    "inventory_depletion_rate",
]


@dataclass
class CandidateFeatures:
    severity: float
    causal_strength: float
    edge_lag: float
    temporal_precedence: float
    lag_residual: float
    criticality_k: float
    lifecycle_feasibility_i: float
    inventory_depletion_rate: float

    def to_array(self) -> np.ndarray:
        return np.array(
            [getattr(self, k) for k in FEATURE_NAMES], dtype=float
        )

    def to_dict(self) -> dict:
        return asdict(self)


def _first_anomaly_time(
    scores: np.ndarray, node_idx: int, node_baseline_p99: float, after: int = 0
) -> int | None:
    above = np.where(scores[after:, node_idx] >= node_baseline_p99)[0]
    return int(above[0] + after) if above.size else None


PRIORITY_NODE_BY_ARCHETYPE = {
    "DI": "asset_priority",
    "SE": "product_priority",
    "CM": "end_use_criticality",
}


def extract_features(
    candidate: str,
    target_node: str,
    archetype: str,
    trajectory_values: np.ndarray,
    trajectory_nodes: list[str],
    detection_time: int,
    injection_time: int,
    candidate_graph: TemporalDAG | None = None,
    calibration_means: dict[str, float] | None = None,
    calibration_stds: dict[str, float] | None = None,
    edge_score: float | None = None,
    edge_lag: float | None = None,
    feasibility_alpha: float = FEASIBILITY_ALPHA,
    feasibility_floor: float = FEASIBILITY_FLOOR,
) -> CandidateFeatures:
    """Extract z_i(e) for a single (candidate, event) pair.

    `candidate_graph=None` is the no-graph regime: edge features collapse to an
    uninformative prior so the ranker cannot covertly recover the true graph.
    `calibration_means` supplies per-node baseline means used by the lifecycle
    feasibility feature; if absent it falls back to the window mean.
    """
    schema = SCHEMA_DIMS.get(archetype, {})
    cand_idx = trajectory_nodes.index(candidate)

    # Severity = max absolute z-score over [0, detection_time] for the candidate
    win = trajectory_values[: detection_time + 1, cand_idx]
    win_mean = win.mean() if win.size else 0.0
    win_std = win.std() + 1e-9
    severity = float(np.abs(trajectory_values[: detection_time + 1, cand_idx] - win_mean).max() / win_std)

    # Edge-level features. Use candidate_graph only if provided (Bug 1 fix:
    # no-graph regime must not query the true dag for edges).
    if edge_score is None or edge_lag is None:
        if candidate_graph is not None:
            for e in candidate_graph.parents(target_node):
                if e.src == candidate:
                    if edge_score is None:
                        edge_score = 1.0
                    if edge_lag is None:
                        edge_lag = float(e.lag.expected())
                    break
        if edge_score is None:
            # Indirect ancestor or no-graph regime — uninformative prior
            edge_score = 0.1
        if edge_lag is None:
            edge_lag = 1.0

    # Temporal precedence: when did candidate first deviate above its own p99 baseline?
    baseline_p99 = float(np.quantile(np.abs(win - win_mean) / win_std, 0.99))
    first_t = _first_anomaly_time(
        np.abs(trajectory_values - win_mean) / win_std, cand_idx, baseline_p99, after=0
    )
    if first_t is None:
        temporal_precedence = float(max(detection_time - injection_time, 0))
    else:
        temporal_precedence = float(detection_time - first_t)
    lag_residual = float(abs(edge_lag - temporal_precedence))

    # Bug 3 fix: criticality_k is the priority-node trajectory value at detection time,
    # not a constant. Falls back to the constant only if the priority node is absent.
    priority_node = PRIORITY_NODE_BY_ARCHETYPE.get(archetype)
    if priority_node and priority_node in trajectory_nodes:
        pri_idx = trajectory_nodes.index(priority_node)
        criticality_k = float(trajectory_values[detection_time, pri_idx])
    else:
        criticality_k = TARGET_CRITICALITY

    # lifecycle_feasibility_i: intervention recoverability of candidate i (§5.4).
    # A candidate already displaced far from its calibrated baseline at detection is
    # only partially recoverable, so stabilizing it yields proportionally less of the
    # counterfactual loss avoided. Computed for ALL candidates and used identically as
    # the Y-label weight in build_ranking_dataset, so the decision is feature-observable
    # rather than oracle-only. (Previously this was a schema-gated current/baseline ratio
    # that was null for non-lifecycle nodes.)
    mean_i = (
        float(calibration_means[candidate])
        if calibration_means is not None and candidate in calibration_means
        else float(win_mean)
    )
    std_i = (
        float(calibration_stds[candidate])
        if calibration_stds is not None and candidate in calibration_stds
        else float(win_std)
    )
    lifecycle_feasibility_i = intervention_feasibility(
        level=float(trajectory_values[detection_time, cand_idx]),
        mean=mean_i,
        std=std_i,
        alpha=feasibility_alpha,
        floor=feasibility_floor,
    )

    # Inventory depletion rate: slope of the candidate trace over [0, detection_time]
    if schema.get(candidate) == "inventory" and detection_time >= 5:
        ts = np.arange(detection_time + 1)
        vals = trajectory_values[: detection_time + 1, cand_idx]
        slope = float(np.polyfit(ts, vals, 1)[0])
        # negative slope = depletion, take abs and clip
        inventory_depletion_rate = float(max(-slope, 0.0))
    else:
        inventory_depletion_rate = 0.0

    return CandidateFeatures(
        severity=severity,
        causal_strength=float(edge_score),
        edge_lag=float(edge_lag),
        temporal_precedence=float(temporal_precedence),
        lag_residual=float(lag_residual),
        criticality_k=float(criticality_k),
        lifecycle_feasibility_i=float(lifecycle_feasibility_i),
        inventory_depletion_rate=float(inventory_depletion_rate),
    )
