"""Evidence packet ℐe construction (§5.5)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np

from dacri.bench import TemporalDAG


InputRegime = Literal["full", "severity_only", "free_form", "guarded"]

ActionStatus = Literal["intervene", "no_action"]

# Per-archetype simulation step meaning. The guarded regime states the unit
# explicitly so the language layer cannot invent one (e.g. "within hours").
ARCHETYPE_TIME_UNIT = {
    "DI": "days",
    "SE": "days",
    "CM": "weeks",
}

# Keys that carry counterfactual ground truth. They must never reach a prompt:
# exposing them lets the language layer re-rank against test labels instead of
# explaining the policy's decision.
LEAKY_ALTERNATIVE_KEYS = frozenset(
    {"net_value", "y", "y_label", "y_true", "confidence_y", "label"}
)


@dataclass
class PacketEdge:
    src: str
    dst: str
    lag: float
    edge_strength: float


@dataclass
class EvidencePacket:
    archetype: str
    flagged_kpi: str
    detection_time: int
    severity: float
    top_candidate: str
    candidate_feature_vector: dict[str, float]
    causal_path: list[PacketEdge]
    kpi_evidence_window: dict[str, list[float]]  # node -> values over window
    downstream_criticality: float
    lifecycle_feasibility: float
    recommended_action_template: str
    confidence_y: float
    ranked_alternatives: list[dict[str, float | str]] = field(default_factory=list)
    # --- guarded-regime fields (unused by the "full" regime) ---
    # The decision is made by the DACRI policy, not by the language layer.
    action_status: ActionStatus = "intervene"
    locked_target: str | None = None
    # Deployable ranker output. Unlike confidence_y this is available at
    # decision time and carries no counterfactual label information.
    ranker_score: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["causal_path"] = [asdict(e) for e in self.causal_path]
        return d

    def _safe_alternatives(self) -> list[dict[str, float | str]]:
        """Alternatives with every ground-truth field stripped."""
        return [
            {k: v for k, v in alt.items() if k not in LEAKY_ALTERNATIVE_KEYS}
            for alt in self.ranked_alternatives
        ]

    @property
    def time_unit(self) -> str:
        return ARCHETYPE_TIME_UNIT.get(self.archetype, "steps")

    def to_full_text(self) -> str:
        path_str = " → ".join(
            [self.causal_path[0].src] + [e.dst for e in self.causal_path]
        ) if self.causal_path else "(no causal path supplied)"
        lines = [
            f"ARCHETYPE: {self.archetype}",
            f"FLAGGED KPI: {self.flagged_kpi} (severity {self.severity:.2f}) at t={self.detection_time}",
            f"TOP-RANKED INTERVENTION TARGET: {self.top_candidate}",
            f"EVIDENCE PATH (from intervention target to flagged KPI): {path_str}",
            "PATH EDGES:",
        ]
        for e in self.causal_path:
            lines.append(f"  {e.src} → {e.dst}  lag={e.lag:.1f}  strength={e.edge_strength:.3f}")
        lines.append(f"DOWNSTREAM CRITICALITY of {self.flagged_kpi}: {self.downstream_criticality:.2f}")
        lines.append(f"LIFECYCLE FEASIBILITY of {self.top_candidate}: {self.lifecycle_feasibility:.2f}")
        lines.append(f"CANDIDATE FEATURE VECTOR: {json.dumps(self.candidate_feature_vector, indent=None)}")
        lines.append(f"RECOMMENDED ACTION TEMPLATE: {self.recommended_action_template}")
        if self.ranked_alternatives:
            lines.append(
                "RANKED ALTERNATIVES: "
                + json.dumps(self.ranked_alternatives, separators=(",", ":"))
            )
        lines.append(f"BENCHMARK NET-VALUE SCORE Y_i,e: {self.confidence_y:.2f}")
        return "\n".join(lines)

    def to_guarded_text(self) -> str:
        """Serialization for the guarded explanation layer.

        Differs from ``to_full_text`` in three ways that matter:
        the DACRI decision is stated as already locked, no counterfactual
        ground truth (``confidence_y`` or per-alternative ``net_value``)
        is exposed, and units and the meaning of feasibility are stated so
        the language layer cannot invent them.
        """
        acting = self.action_status == "intervene"
        # Under no_action the top-ranked node is context, not a target. Naming
        # it as one would contradict the decision the packet just locked.
        subject = self.locked_target if acting else self.top_candidate
        subject = subject or self.top_candidate
        path_str = " → ".join(
            [self.causal_path[0].src] + [e.dst for e in self.causal_path]
        ) if self.causal_path else "(no causal path supplied)"
        lines = [
            f"ARCHETYPE: {self.archetype}",
            f"TIME UNIT: 1 step = 1 {self.time_unit[:-1] if self.time_unit.endswith('s') else self.time_unit}",
            f"FLAGGED KPI: {self.flagged_kpi} (severity {self.severity:.2f}) at t={self.detection_time}",
            f"DACRI DECISION (already made, not revisable): {self.action_status.upper()}",
        ]
        if acting:
            lines.append(f"LOCKED INTERVENTION TARGET: {subject}")
            path_label = "from intervention target to flagged KPI"
        else:
            lines.append(
                "LOCKED INTERVENTION TARGET: none — no candidate cleared the "
                "policy's action threshold, so the decision is to keep monitoring"
            )
            lines.append(
                f"HIGHEST-RANKED CANDIDATE (considered and NOT selected): {subject}"
            )
            path_label = "from the highest-ranked candidate to flagged KPI"
        lines += [
            f"EVIDENCE PATH ({path_label}): {path_str}",
            "PATH EDGES:",
        ]
        for e in self.causal_path:
            lines.append(
                f"  {e.src} → {e.dst}  lag={e.lag:.1f} {self.time_unit}"
                f"  strength={e.edge_strength:.3f}"
            )
        lines.append(
            f"DOWNSTREAM CRITICALITY of {self.flagged_kpi}: "
            f"{self.downstream_criticality:.2f}"
        )
        lines.append(
            f"LIFECYCLE FEASIBILITY of {subject}: {self.lifecycle_feasibility:.2f} "
            "(benchmark attenuation factor applied to the modeled intervention "
            "effect; NOT a probability that the action succeeds)"
        )
        lines.append(
            f"CANDIDATE FEATURE VECTOR: "
            f"{json.dumps(self.candidate_feature_vector, indent=None)}"
        )
        lines.append(f"RANKER SCORE for {subject}: {self.ranker_score:.4f}")
        if acting:
            lines.append(f"ACTION TEMPLATE: {self.recommended_action_template}")
        else:
            lines.append("ACTION TEMPLATE: none — continue monitoring only.")
        alternatives = self._safe_alternatives()
        if alternatives:
            label = (
                "OTHER CANDIDATES CONSIDERED (ranker scores only, already "
                "rejected by the policy)"
                if acting
                else "CANDIDATES CONSIDERED (ranker scores only; none selected)"
            )
            lines.append(label + ": " + json.dumps(alternatives, separators=(",", ":")))
        return "\n".join(lines)

    def to_severity_only_text(self) -> str:
        return (
            f"An anomaly was detected on KPI '{self.flagged_kpi}' "
            f"with severity {self.severity:.2f} at time t={self.detection_time} "
            f"in archetype {self.archetype}. No causal context provided."
        )

    def to_free_form_text(self) -> str:
        win = self.kpi_evidence_window
        lines = [f"Raw trajectory dump around t={self.detection_time} in archetype {self.archetype}:"]
        for node, vals in win.items():
            sample = ", ".join(f"{v:.3f}" for v in vals[-10:])
            lines.append(f"  {node}: [..., {sample}]")
        return "\n".join(lines)

    def serialize(self, regime: InputRegime) -> str:
        if regime == "full":
            return self.to_full_text()
        if regime == "guarded":
            return self.to_guarded_text()
        if regime == "severity_only":
            return self.to_severity_only_text()
        if regime == "free_form":
            return self.to_free_form_text()
        raise ValueError(regime)


def build_packet(
    dag: TemporalDAG,
    flagged_kpi: str,
    detection_time: int,
    severity: float,
    top_candidate: str,
    candidate_features: dict[str, float],
    trajectory_values: np.ndarray,
    trajectory_nodes: list[str],
    window: int = 30,
    confidence_y: float = 0.0,
    ranked_alternatives: list[dict[str, float | str]] | None = None,
    discovered_path: list[PacketEdge] | None = None,
    archetype_action_templates: dict[str, str] | None = None,
    action_status: ActionStatus = "intervene",
    ranker_score: float = 0.0,
) -> EvidencePacket:
    if discovered_path is None:
        path: list[PacketEdge] = []
        current = top_candidate
        visited = {current}
        while current != flagged_kpi:
            for e in dag.children(current):
                if e.dst not in visited and (
                    e.dst == flagged_kpi or flagged_kpi in dag.descendants(e.dst)
                ):
                    path.append(PacketEdge(
                        src=e.src, dst=e.dst,
                        lag=float(e.lag.expected()),
                        edge_strength=float(abs(e.weight)),
                    ))
                    visited.add(e.dst)
                    current = e.dst
                    break
            else:
                break
        discovered_path = path

    window_start = max(0, detection_time - window + 1)
    window_end = detection_time + 1
    win_data = {}
    for n in {top_candidate, flagged_kpi, *[e.src for e in discovered_path], *[e.dst for e in discovered_path]}:
        if n in trajectory_nodes:
            idx = trajectory_nodes.index(n)
            win_data[n] = trajectory_values[window_start:window_end, idx].tolist()

    archetype_action_templates = archetype_action_templates or {
        "DI": "Stabilize {cand} at its calibrated baseline after detection.",
        "SE": "Stabilize {cand} at its calibrated baseline after detection.",
        "CM": "Stabilize {cand} at its calibrated baseline after detection.",
    }
    tmpl = archetype_action_templates.get(dag.archetype, "Stabilize {cand}.")
    recommended_action = tmpl.format(cand=top_candidate)

    downstream_criticality = float(candidate_features.get("criticality_k", 0.0))
    lifecycle_feasibility = float(candidate_features.get("lifecycle_feasibility_i", 0.0))

    return EvidencePacket(
        archetype=dag.archetype,
        flagged_kpi=flagged_kpi,
        detection_time=int(detection_time),
        severity=float(severity),
        top_candidate=top_candidate,
        candidate_feature_vector=dict(candidate_features),
        causal_path=list(discovered_path),
        kpi_evidence_window=win_data,
        downstream_criticality=downstream_criticality,
        lifecycle_feasibility=lifecycle_feasibility,
        recommended_action_template=recommended_action,
        confidence_y=float(confidence_y),
        ranked_alternatives=list(ranked_alternatives or []),
        action_status=action_status,
        locked_target=top_candidate if action_status == "intervene" else None,
        ranker_score=float(ranker_score),
    )
