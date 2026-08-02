"""Candidate-set construction C(e) per §4."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dacri.bench import TemporalDAG


# Per-archetype service-risk node (§2 schema)
SERVICE_RISK_NODE = {
    "DI": "downtime_risk",
    "SE": "production_delay",
    "CM": "allocation_shortfall",
}


@dataclass
class CandidateSet:
    archetype: str
    service_node: str
    candidates: list[str]   # node names
    detection_time: int
    injection_time: int


def build_candidate_set(
    dag: TemporalDAG,
    detection_time: int,
    injection_time: int,
    anomaly_scores: np.ndarray | None = None,
    anomaly_node_order: list[str] | None = None,
    severity_threshold: float = 0.0,
) -> CandidateSet:
    """Candidates = ancestors of the service-risk node in dag. If anomaly_scores is
    provided, filter to those with max score above `severity_threshold`."""
    service = SERVICE_RISK_NODE[dag.archetype]
    cands = sorted(dag.ancestors(service))

    if anomaly_scores is not None and anomaly_node_order is not None:
        kept = []
        order = list(anomaly_node_order)
        for c in cands:
            if c in order:
                j = order.index(c)
                if anomaly_scores[: detection_time + 1, j].max() >= severity_threshold:
                    kept.append(c)
            else:
                kept.append(c)
        cands = kept

    return CandidateSet(
        archetype=dag.archetype,
        service_node=service,
        candidates=cands,
        detection_time=detection_time,
        injection_time=injection_time,
    )
