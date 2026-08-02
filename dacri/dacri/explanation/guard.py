"""Deterministic guard for the explanation layer (§8.7, guarded redesign).

The language layer drafts prose; it does not decide. Every draft passes a
deterministic validator before an operator sees it. Drafts that change the
decision, name entities absent from the packet, misstate a lag, invent a
number, or assert something the packet does not support are rejected, and a
deterministic template is served instead.

Reporting rule: raw first-pass success and guarded final success are separate
numbers. Guarded success is a property of the wrapper, not of the model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .packet import EvidencePacket


# Phrases that assert more than an evidence packet can support. The packet
# gives a modeled path and an attenuation factor; it does not identify a
# verified root cause, and it does not predict outcomes.
#
# These are checked negation-aware: "the target is not the root cause" and
# "this does not guarantee recovery" are exactly what we want the layer to
# say, so flagging them would penalize correct hedging and inflate the
# fallback rate for the wrong reason.
NEGATABLE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\broot cause\b", "asserts a verified root cause"),
    (r"\bguarantee(?:s|d|ing)?\b", "guarantees an outcome"),
    (r"\b(?:will|shall) (?:restore|recover|resolve|fix|prevent|eliminate)\b",
     "guarantees an outcome"),
    (r"\bcertain(?:ly)? to\b", "guarantees an outcome"),
    (r"\bprobability of (?:success|recovery)\b", "reads feasibility as a probability"),
)

# These are wrong regardless of surrounding negation.
BANNED_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\b\d+(?:\.\d+)?\s*%\s*(?:chance|likelihood|probability)", "invents a probability"),
    (r"\b(?:hours?|minutes?|seconds?|months?|quarters?|years?)\b", "invents a time unit"),
)

# Negation/contrast cues that make a NEGATABLE_PATTERNS hit acceptable.
_NEGATION_CUES = (
    "not ", "n't", "rather than", "distinct from", "differs from",
    "instead of", "as opposed to", "no ", "without ", "cannot", "may not",
    "does not", "is not", "need not", "unlike",
)
_NEGATION_WINDOW = 80

# Numeric tokens the model may always use: small integers and the ordinals of
# a ranked list are structural, not evidential.
_ALWAYS_ALLOWED_NUMBERS = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0}

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass
class ValidationResult:
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    # Individual checks, reported separately so a rejection can be attributed.
    decision_preserved: bool = True
    entities_supported: bool = True
    edges_supported: bool = True
    lags_supported: bool = True
    numbers_supported: bool = True
    language_supported: bool = True

    @property
    def rejected(self) -> bool:
        return not self.accepted


# Literals the guarded packet prints itself. Quoting them back is grounded.
_PACKET_LITERALS = frozenset(
    {"NO_ACTION", "INTERVENE", "TIME_UNIT", "RANKER_SCORE", "DACRI"}
)


def _vocabulary(packet: EvidencePacket) -> set[str]:
    vocab = {packet.flagged_kpi, packet.top_candidate}
    if packet.locked_target:
        vocab.add(packet.locked_target)
    for e in packet.causal_path:
        vocab.add(e.src)
        vocab.add(e.dst)
    vocab.update(packet.candidate_feature_vector)
    vocab.update(packet.kpi_evidence_window)
    for alt in packet.ranked_alternatives:
        node = alt.get("node")
        if isinstance(node, str):
            vocab.add(node)
    vocab.update(_PACKET_LITERALS)
    return vocab


def _vocabulary_folded(packet: EvidencePacket) -> set[str]:
    """Lowercased vocabulary: a node capitalized at a sentence start is grounded."""
    return {v.lower() for v in _vocabulary(packet)}


def _derived_numbers(packet: EvidencePacket) -> set[float]:
    """Quantities correctly derived from packet values.

    Explanations legitimately show their working: "a total lag of 10 weeks
    (6+1+3)" and "combined strength 0.1375 (0.55*0.5*0.5)" are arithmetic over
    packet edges, not invented numbers. Treating them as hallucinations would
    inflate the fallback rate and understate the model, which is the same class
    of measurement error this redesign exists to remove.
    """
    derived: set[float] = set()
    lags = [float(e.lag) for e in packet.causal_path][:8]
    strengths = [float(e.edge_strength) for e in packet.causal_path][:8]
    for values, combine, identity in (
        (lags, lambda a, b: a + b, 0.0),
        (strengths, lambda a, b: a * b, 1.0),
    ):
        for mask in range(1, 1 << len(values)):
            acc = identity
            for i, value in enumerate(values):
                if mask & (1 << i):
                    acc = combine(acc, value)
            derived.add(round(acc, 4))
    return derived


def _supported_numbers(packet: EvidencePacket) -> set[float]:
    """Every number the packet states, plus quantities derivable from them."""
    numbers: set[float] = set(_ALWAYS_ALLOWED_NUMBERS)
    numbers |= _derived_numbers(packet)
    numbers.add(float(packet.detection_time))
    for value in (
        packet.severity,
        packet.downstream_criticality,
        packet.lifecycle_feasibility,
        packet.ranker_score,
    ):
        numbers.add(round(float(value), 2))
        numbers.add(round(float(value), 4))
    for e in packet.causal_path:
        numbers.add(round(float(e.lag), 1))
        numbers.add(round(float(e.edge_strength), 3))
    for value in packet.candidate_feature_vector.values():
        numbers.add(round(float(value), 2))
        numbers.add(round(float(value), 3))
        numbers.add(round(float(value), 4))
    for alt in packet.ranked_alternatives:
        for _key, value in alt.items():
            if isinstance(value, (int, float)):
                numbers.add(round(float(value), 4))
    return numbers


def _number_is_supported(token: float, supported: set[float]) -> bool:
    return any(abs(token - s) <= 5e-3 for s in supported)


def _is_negated(text: str, start: int) -> bool:
    """Does a negation or contrast cue precede this position closely enough?"""
    window = text[max(0, start - _NEGATION_WINDOW):start].lower()
    return any(cue in window for cue in _NEGATION_CUES)


def _language_violations(explanation: str) -> list[str]:
    violations: list[str] = []
    for pattern, why in NEGATABLE_PATTERNS:
        for match in re.finditer(pattern, explanation, flags=re.IGNORECASE):
            if not _is_negated(explanation, match.start()):
                violations.append(why)
                break
    for pattern, why in BANNED_PATTERNS:
        if re.search(pattern, explanation, flags=re.IGNORECASE):
            violations.append(why)
    return violations


def validate(
    parsed: dict | None,
    packet: EvidencePacket,
    *,
    check_numbers: bool = True,
) -> ValidationResult:
    """Validate one parsed model output against its packet.

    ``parsed`` is the decoded JSON object, or ``None`` when decoding failed.
    """
    if parsed is None:
        return ValidationResult(accepted=False, reasons=["output is not valid JSON"])

    reasons: list[str] = []
    result = ValidationResult(accepted=True)

    explanation = str(parsed.get("explanation") or "").strip()
    if not explanation:
        result.accepted = False
        reasons.append("empty explanation")

    vocab = _vocabulary(packet)
    target = packet.locked_target or packet.top_candidate

    # 1. Decision preservation. The schema no longer asks the model for a
    # target, so any target-like field it volunteers is itself a violation.
    for stray in ("recommended_intervention", "recommended_target", "action"):
        if stray in parsed:
            result.decision_preserved = False
            reasons.append(f"output attempts to set the decision field '{stray}'")

    if packet.action_status == "intervene":
        # Naming a different candidate as the thing to act on is a decision change.
        for alt in packet.ranked_alternatives:
            node = alt.get("node")
            if not isinstance(node, str) or node == target:
                continue
            if re.search(
                rf"\b(?:intervene|act|stabilize|stabilise|recommend\w*)\b[^.]*\b{re.escape(node)}\b",
                explanation,
                flags=re.IGNORECASE,
            ):
                result.decision_preserved = False
                reasons.append(f"explanation redirects the action to '{node}'")
    else:
        if re.search(r"\b(?:intervene|stabilize|stabilise)\b", explanation, re.IGNORECASE):
            result.decision_preserved = False
            reasons.append("explanation proposes an action under a no_action decision")

    # 2. Entity grounding: every node-like token must exist in the packet.
    claims = parsed.get("causal_claims")
    claims = claims if isinstance(claims, list) else []
    for claim in claims:
        if not isinstance(claim, dict):
            result.entities_supported = False
            reasons.append("malformed causal claim")
            continue
        cause = str(claim.get("cause") or "").strip()
        effect = str(claim.get("effect") or "").strip()
        for node in (cause, effect):
            if node and node.lower() not in {v.lower() for v in vocab}:
                result.entities_supported = False
                reasons.append(f"claim names unknown node '{node}'")

    # 3. Edge grounding: claimed pairs must be packet edges, or the path's
    # endpoints (the packet asserts the end-to-end path, not just each hop).
    supported_edges = {(e.src, e.dst) for e in packet.causal_path}
    if packet.causal_path:
        supported_edges.add(
            (packet.causal_path[0].src, packet.causal_path[-1].dst)
        )
    edge_lags = {(e.src, e.dst): float(e.lag) for e in packet.causal_path}
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        cause = str(claim.get("cause") or "").strip()
        effect = str(claim.get("effect") or "").strip()
        if not cause or not effect:
            continue
        if (cause, effect) not in supported_edges:
            result.edges_supported = False
            reasons.append(f"unsupported causal claim {cause} → {effect}")
            continue
        # 4. Lag grounding.
        lag = claim.get("lag")
        if lag is None:
            continue
        try:
            lag_value = float(lag)
        except (TypeError, ValueError):
            result.lags_supported = False
            reasons.append(f"non-numeric lag on {cause} → {effect}")
            continue
        expected = edge_lags.get((cause, effect))
        if expected is None:
            # end-to-end pair: total path lag
            expected = sum(edge_lags.values())
        if abs(lag_value - expected) > 0.05:
            result.lags_supported = False
            reasons.append(
                f"lag {lag_value} on {cause} → {effect} does not match packet ({expected})"
            )

    # 5. Numeric grounding on the free text.
    if check_numbers:
        supported_numbers = _supported_numbers(packet)
        for match in _NUMBER_RE.finditer(explanation):
            try:
                token = float(match.group())
            except ValueError:
                continue
            if not _number_is_supported(token, supported_numbers):
                result.numbers_supported = False
                reasons.append(f"number {match.group()} is not in the packet")

    # 6. Language checks for claims the packet cannot support.
    for why in _language_violations(explanation):
        result.language_supported = False
        reasons.append(why)

    # An unknown node mentioned in prose is also ungrounded, but only count
    # tokens that look like packet identifiers (snake_case), to avoid flagging
    # ordinary English.
    vocab_folded = _vocabulary_folded(packet)
    for match in _WORD_RE.finditer(explanation):
        token = match.group()
        if "_" in token and token.lower() not in vocab_folded:
            result.entities_supported = False
            reasons.append(f"explanation names unknown entity '{token}'")

    result.accepted = (
        result.accepted
        and result.decision_preserved
        and result.entities_supported
        and result.edges_supported
        and result.lags_supported
        and result.numbers_supported
        and result.language_supported
    )
    # Deduplicate while preserving order.
    seen: set[str] = set()
    result.reasons = [r for r in reasons if not (r in seen or seen.add(r))]
    return result


def deterministic_template(packet: EvidencePacket) -> str:
    """Evidence-only explanation built by string substitution.

    Serves two roles: the fallback when a draft is rejected, and the baseline
    condition that any language layer must beat to justify its cost.
    """
    unit = packet.time_unit
    if packet.action_status == "no_action":
        return (
            f"{packet.flagged_kpi} is flagged at t={packet.detection_time} "
            f"with severity {packet.severity:.2f} in the {packet.archetype} "
            f"archetype. DACRI's score-based abstention rule selects no action "
            f"for this packet; this does not establish that every candidate has "
            f"nonpositive net value. Continue monitoring {packet.flagged_kpi}."
        )

    target = packet.locked_target or packet.top_candidate
    if packet.causal_path:
        hops = " → ".join(
            [packet.causal_path[0].src] + [e.dst for e in packet.causal_path]
        )
        total_lag = sum(float(e.lag) for e in packet.causal_path)
        path_sentence = (
            f"The modeled path is {hops}, with a total modeled lag of "
            f"{total_lag:.1f} {unit}."
        )
    else:
        path_sentence = "The packet supplies no causal path for this candidate."

    return (
        f"{packet.flagged_kpi} is flagged at t={packet.detection_time} with "
        f"severity {packet.severity:.2f} in the {packet.archetype} archetype "
        f"(1 step = 1 {unit[:-1] if unit.endswith('s') else unit}). "
        f"DACRI ranks {target} as the highest net-value intervention target, "
        f"with ranker score {packet.ranker_score:.4f}. {path_sentence} "
        f"Downstream criticality of {packet.flagged_kpi} is "
        f"{packet.downstream_criticality:.2f} and the benchmark feasibility "
        f"attenuation on {target} is {packet.lifecycle_feasibility:.2f}; "
        f"feasibility scales the modeled intervention effect and is not a "
        f"probability of success. {packet.recommended_action_template} "
        f"This ranking is a benchmark result, not a validated operational outcome."
    )


def apply_guard(
    parsed: dict | None,
    packet: EvidencePacket,
    *,
    check_numbers: bool = True,
) -> tuple[str, ValidationResult, bool]:
    """Return the text an operator would see, plus how it was produced.

    Third element is ``True`` when the deterministic template was substituted.
    """
    result = validate(parsed, packet, check_numbers=check_numbers)
    if result.accepted and parsed is not None:
        return str(parsed.get("explanation") or "").strip(), result, False
    return deterministic_template(packet), result, True
