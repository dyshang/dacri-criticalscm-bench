"""Smoke tests for the explanation layer (§8.7)."""
from __future__ import annotations

import numpy as np
import pytest

from dacri.archetypes import build_di
from dacri.calibration import load_disruption_library
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.explanation import (
    DummyClient,
    actionability_score,
    build_packet,
    extract_causal_claims,
    faithfulness_score,
    generation_consistency,
    hallucination_rate,
)
from dacri.explanation.llm import SYSTEM_PROMPT
from dacri.losses import DILoss
from dacri.ranking import FEATURE_NAMES
from dacri.ranking.harness import build_ranking_dataset


def _packet_for_di():
    dag = build_di()
    cal = di_cal(dag)
    templates = load_disruption_library("configs/disruptions_di.yaml")
    eps = build_ranking_dataset(
        dag=dag, cal=cal, templates=templates, loss_class=DILoss,
        loss_horizon=30, n_episodes=1, n_steps=80, base_seed=0,
    )
    dp = eps[0]
    top_idx = int(np.argmax(dp.y_labels))
    top = dp.candidates[top_idx]
    feature_vec = {FEATURE_NAMES[k]: float(dp.feature_matrix[top_idx, k])
                   for k in range(dp.feature_matrix.shape[1])}
    from dacri.bench import ARSimulator, sample_event
    rng = np.random.default_rng(dp.episode_seed)
    template = templates[int(rng.integers(0, len(templates)))]
    inj_range = (80 // 4, 80 // 2)
    event = sample_event(template, inj_range, rng)
    sim = ARSimulator(dag, cal, seed=dp.episode_seed)
    factual = sim.simulate(80, disruption_schedule=[event])
    det_time = min(event.injection_time + 5, 79)
    packet = build_packet(
        dag=dag, flagged_kpi="downtime_risk", detection_time=det_time,
        severity=2.0, top_candidate=top, candidate_features=feature_vec,
        trajectory_values=factual.values,
        trajectory_nodes=list(factual.node_order),
        confidence_y=float(dp.y_labels[top_idx]),
    )
    return dag, packet


def test_packet_serializes_three_regimes() -> None:
    _, packet = _packet_for_di()
    full = packet.serialize("full")
    sev = packet.serialize("severity_only")
    free = packet.serialize("free_form")
    assert "FLAGGED KPI" in full and packet.top_candidate in full
    assert "TOP-RANKED INTERVENTION TARGET" in full
    assert "CANDIDATE CAUSE" not in full
    assert "severity" in sev.lower()
    assert "trajectory" in free.lower()


def test_dummy_client_generates() -> None:
    _, packet = _packet_for_di()
    client = DummyClient()
    out = client.generate(SYSTEM_PROMPT, packet.serialize("full"), n_samples=3)
    assert len(out) == 3
    assert all(packet.flagged_kpi in s or packet.top_candidate in s for s in out)


def test_extract_causal_claims() -> None:
    text = "spare_buffer_level causes downtime_risk. recycler_recovery_yield → spare_buffer_level → downtime_risk."
    vocab = ["spare_buffer_level", "downtime_risk", "recycler_recovery_yield"]
    claims = extract_causal_claims(text, vocab)
    pairs = {(c.cause, c.effect) for c in claims}
    assert ("spare_buffer_level", "downtime_risk") in pairs
    assert ("recycler_recovery_yield", "spare_buffer_level") in pairs


def test_faithfulness_score_on_dummy() -> None:
    dag, packet = _packet_for_di()
    client = DummyClient()
    text = client.generate(SYSTEM_PROMPT, packet.serialize("full"))[0]
    fs = faithfulness_score(text, packet, dag.nodes)
    assert fs["n_claims"] >= 1
    # the dummy template mentions the candidate -> flagged_kpi pair which is supported
    assert fs["score"] >= 0.5


def test_actionability_pass() -> None:
    _, packet = _packet_for_di()
    text = (
        f"We recommend stabilizing {packet.top_candidate} to reduce downstream "
        f"downtime risk on {packet.flagged_kpi}."
    )
    score = actionability_score(text, packet)
    assert score["passes_all_three"] is True


def test_hallucination_rate_clean_on_dummy() -> None:
    dag, packet = _packet_for_di()
    text = DummyClient().generate(SYSTEM_PROMPT, packet.serialize("full"))[0]
    hr = hallucination_rate(text, packet, dag)
    assert hr["rate"] <= 0.5  # dummy claims include a→b path, which should be in the true DAG


def test_consistency_perfect_for_identical_samples() -> None:
    vocab = ["a", "b"]
    samples = ["a causes b. a → b.", "a causes b again.", "a leads to b."]
    cons = generation_consistency(samples, vocab)
    assert cons["score"] == 1.0
