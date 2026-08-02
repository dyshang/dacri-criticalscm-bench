"""Actionability rubric for generated explanations (§5.5)."""
from __future__ import annotations

import re

from .packet import EvidencePacket


_INTERVENTION_VERBS = (
    "stabiliz", "stabilis", "hold", "freez", "interven", "rebalanc",
    "reorder", "mitigat", "restor", "recover", "redirect", "expedit",
    "reallocat", "throttl", "redeploy", "recommend",
)
_OUTCOME_TERMS = (
    "downtime", "shortage", "delay", "service", "buffer", "yield",
    "production", "allocation", "loss avoided", "downstream", "risk"
)


def actionability_score(text: str, packet: EvidencePacket) -> dict:
    """Rule-based three-point rubric: intervention verb + target node mention + outcome term."""
    text_low = text.lower()
    has_intervention = any(v in text_low for v in _INTERVENTION_VERBS)
    has_target = packet.top_candidate.lower() in text_low or re.search(
        re.escape(packet.top_candidate).replace("_", r"[_\s]"), text_low
    ) is not None
    has_outcome = any(o in text_low for o in _OUTCOME_TERMS)
    pass_rate = float(has_intervention) + float(has_target) + float(has_outcome)
    return {
        "intervention": bool(has_intervention),
        "target": bool(has_target),
        "outcome": bool(has_outcome),
        "score": pass_rate / 3.0,
        "passes_all_three": bool(has_intervention and has_target and has_outcome),
    }
