"""Tests for the guarded explanation layer (§8.7 redesign)."""
from __future__ import annotations

import pytest

from dacri.explanation.guard import (
    apply_guard,
    deterministic_template,
    validate,
)
from dacri.explanation.packet import EvidencePacket, PacketEdge


def make_packet(**overrides) -> EvidencePacket:
    defaults = dict(
        archetype="DI",
        flagged_kpi="service_risk",
        detection_time=42,
        severity=3.25,
        top_candidate="spare_buffer_level",
        candidate_feature_vector={"severity": 3.25, "criticality_k": 0.80},
        causal_path=[
            PacketEdge("spare_buffer_level", "repair_backlog", 2.0, 0.640),
            PacketEdge("repair_backlog", "service_risk", 3.0, 0.510),
        ],
        kpi_evidence_window={"service_risk": [1.0, 2.0]},
        downstream_criticality=0.80,
        lifecycle_feasibility=0.55,
        recommended_action_template="Stabilize spare_buffer_level at its calibrated baseline after detection.",
        confidence_y=0.1234,
        ranked_alternatives=[
            {"node": "spare_buffer_level", "ranker_score": 1.2345},
            {"node": "repair_capacity", "ranker_score": 0.4321},
        ],
        action_status="intervene",
        locked_target="spare_buffer_level",
        ranker_score=1.2345,
    )
    defaults.update(overrides)
    return EvidencePacket(**defaults)


# --- leakage ---------------------------------------------------------------

def test_guarded_regime_hides_counterfactual_label():
    packet = make_packet()
    text = packet.serialize("guarded")
    assert "0.1234" not in text
    assert "BENCHMARK NET-VALUE" not in text
    assert "net_value" not in text


def test_guarded_regime_strips_leaky_alternative_keys():
    packet = make_packet(
        ranked_alternatives=[
            {"node": "repair_capacity", "ranker_score": 0.4321, "net_value": 0.99},
        ]
    )
    text = packet.serialize("guarded")
    assert "0.99" not in text
    assert "ranker_score" in text


def test_full_regime_is_unchanged():
    """The completed 540-call study must stay reproducible."""
    packet = make_packet()
    text = packet.serialize("full")
    assert "BENCHMARK NET-VALUE SCORE" in text
    assert "0.12" in text


def test_guarded_regime_states_time_unit_and_feasibility_meaning():
    packet = make_packet()
    text = packet.serialize("guarded")
    assert "TIME UNIT" in text
    assert "NOT a probability" in text
    assert "1 day" in text
    assert make_packet(archetype="CM").serialize("guarded").count("week") >= 1


# --- validator: acceptance -------------------------------------------------

def test_accepts_grounded_output():
    packet = make_packet()
    parsed = {
        "explanation": (
            "service_risk was flagged at t=42 with severity 3.25. The ranked "
            "target spare_buffer_level reaches it through repair_backlog with a "
            "modeled lag of 2.0 days. Downstream criticality is 0.80."
        ),
        "causal_claims": [
            {"cause": "spare_buffer_level", "effect": "repair_backlog", "lag": 2.0},
        ],
    }
    result = validate(parsed, packet)
    assert result.accepted, result.reasons


def test_accepts_negated_root_cause_and_guarantee_language():
    """Correct hedging must not be penalized as an unsupported claim."""
    packet = make_packet()
    parsed = {
        "explanation": (
            "spare_buffer_level is the intervention target, not the root cause "
            "of the disruption. Acting there does not guarantee recovery."
        ),
        "causal_claims": [],
    }
    result = validate(parsed, packet)
    assert result.language_supported, result.reasons


# --- validator: rejection --------------------------------------------------

def test_rejects_invalid_json():
    assert validate(None, make_packet()).rejected


def test_rejects_decision_field_in_output():
    packet = make_packet()
    parsed = {
        "explanation": "service_risk was flagged.",
        "recommended_intervention": "spare_buffer_level",
        "causal_claims": [],
    }
    result = validate(parsed, packet)
    assert result.rejected
    assert not result.decision_preserved


def test_rejects_redirecting_the_action_to_another_candidate():
    packet = make_packet()
    parsed = {
        "explanation": "We recommend that you intervene on repair_capacity instead.",
        "causal_claims": [],
    }
    result = validate(parsed, packet)
    assert not result.decision_preserved


def test_rejects_action_under_no_action_decision():
    packet = make_packet(action_status="no_action", locked_target=None)
    parsed = {
        "explanation": "Stabilize spare_buffer_level now.",
        "causal_claims": [],
    }
    assert not validate(parsed, packet).decision_preserved


def test_rejects_unknown_node():
    packet = make_packet()
    parsed = {
        "explanation": "service_risk was flagged.",
        "causal_claims": [
            {"cause": "phantom_node", "effect": "service_risk", "lag": None},
        ],
    }
    assert not validate(parsed, packet).entities_supported


def test_rejects_unsupported_edge():
    packet = make_packet()
    parsed = {
        "explanation": "service_risk was flagged.",
        "causal_claims": [
            {"cause": "repair_backlog", "effect": "spare_buffer_level", "lag": None},
        ],
    }
    assert not validate(parsed, packet).edges_supported


def test_rejects_wrong_lag():
    packet = make_packet()
    parsed = {
        "explanation": "service_risk was flagged.",
        "causal_claims": [
            {"cause": "spare_buffer_level", "effect": "repair_backlog", "lag": 9.0},
        ],
    }
    assert not validate(parsed, packet).lags_supported


def test_accepts_end_to_end_pair_with_total_lag():
    packet = make_packet()
    parsed = {
        "explanation": "service_risk was flagged.",
        "causal_claims": [
            {"cause": "spare_buffer_level", "effect": "service_risk", "lag": 5.0},
        ],
    }
    result = validate(parsed, packet)
    assert result.edges_supported and result.lags_supported, result.reasons


def test_accepts_summed_path_lag_with_working_shown():
    """"a total lag of 5.0 days (2+3)" is arithmetic, not invention."""
    packet = make_packet()
    parsed = {
        "explanation": "The total modeled lag is 5.0 days (2.0+3.0).",
        "causal_claims": [],
    }
    result = validate(parsed, packet)
    assert result.numbers_supported, result.reasons


def test_accepts_multiplied_edge_strengths():
    packet = make_packet()
    combined = round(0.640 * 0.510, 4)
    parsed = {
        "explanation": f"Combined causal strength is {combined} (0.64*0.51).",
        "causal_claims": [],
    }
    result = validate(parsed, packet)
    assert result.numbers_supported, result.reasons


def test_accepts_packet_literal_no_action_token():
    """The packet prints NO_ACTION itself; quoting it back is grounded."""
    packet = make_packet(action_status="no_action", locked_target=None)
    parsed = {
        "explanation": "The decision policy selects NO_ACTION and keeps monitoring.",
        "causal_claims": [],
    }
    result = validate(parsed, packet)
    assert result.entities_supported, result.reasons


def test_accepts_node_capitalized_at_sentence_start():
    packet = make_packet()
    parsed = {
        "explanation": "Spare_buffer_level is the selected target.",
        "causal_claims": [],
    }
    result = validate(parsed, packet)
    assert result.entities_supported, result.reasons


def test_rejects_invented_number():
    packet = make_packet()
    parsed = {
        "explanation": "Downstream criticality is 0.97 for service_risk.",
        "causal_claims": [],
    }
    assert not validate(parsed, packet).numbers_supported


def test_rejects_invented_time_unit():
    packet = make_packet()
    parsed = {
        "explanation": "service_risk should recover within a few hours.",
        "causal_claims": [],
    }
    assert not validate(parsed, packet).language_supported


def test_rejects_asserted_root_cause_and_outcome_guarantee():
    packet = make_packet()
    for text in (
        "The root cause is spare_buffer_level.",
        "Acting here will restore service_risk.",
        "There is a 90% chance of recovery.",
    ):
        result = validate({"explanation": text, "causal_claims": []}, packet)
        assert not result.language_supported, text


# --- fallback --------------------------------------------------------------

def test_guard_serves_template_on_rejection():
    packet = make_packet()
    served, result, used_fallback = apply_guard(
        {"explanation": "The root cause is spare_buffer_level.", "causal_claims": []},
        packet,
    )
    assert used_fallback
    assert result.rejected
    assert served == deterministic_template(packet)


def test_guard_passes_accepted_draft_through():
    packet = make_packet()
    draft = "service_risk was flagged at t=42 with severity 3.25."
    served, _, used_fallback = apply_guard(
        {"explanation": draft, "causal_claims": []}, packet
    )
    assert not used_fallback
    assert served == draft


def test_deterministic_template_passes_its_own_validator():
    """The fallback must never itself violate the constraints it enforces."""
    for archetype in ("DI", "SE", "CM"):
        for status in ("intervene", "no_action"):
            packet = make_packet(
                archetype=archetype,
                action_status=status,
                locked_target=None if status == "no_action" else "spare_buffer_level",
            )
            text = deterministic_template(packet)
            result = validate({"explanation": text, "causal_claims": []}, packet)
            assert result.accepted, (archetype, status, result.reasons)


def test_template_is_deterministic():
    packet = make_packet()
    assert deterministic_template(packet) == deterministic_template(packet)


def test_no_action_template_recommends_no_action():
    packet = make_packet(action_status="no_action", locked_target=None)
    text = deterministic_template(packet)
    assert "no action" in text.lower()
    assert "score-based abstention rule" in text
    assert "does not establish" in text
    assert "has positive modeled net value" not in text
    assert "Stabilize" not in text
