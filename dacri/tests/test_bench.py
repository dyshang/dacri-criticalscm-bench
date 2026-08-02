"""Sanity tests for the toy bench."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from dacri.bench import (
    ARSimulator,
    DisruptionEvent,
    DisruptionTemplate,
    Edge,
    Episode,
    LagDistribution,
    NodeCalibration,
    TemporalDAG,
    compute_loss_avoided,
    counterfactual_rollout,
    sample_event,
)


def _tiny_dag() -> TemporalDAG:
    return TemporalDAG(
        archetype="TEST",
        nodes=["a", "b", "c"],
        edges=[
            Edge("a", "b", weight=0.6, lag=LagDistribution("constant", {"value": 2})),
            Edge("b", "c", weight=0.5, lag=LagDistribution("constant", {"value": 1})),
        ],
        time_unit="day",
        ar_order=2,
        seasonal_period=None,
    )


def _tiny_cal() -> dict[str, NodeCalibration]:
    return {
        "a": NodeCalibration("a", mean=10.0, std=1.0, ar_coeffs=[0.4, 0.1]),
        "b": NodeCalibration("b", mean=5.0, std=0.5, ar_coeffs=[0.3, 0.0]),
        "c": NodeCalibration("c", mean=2.0, std=0.2, ar_coeffs=[0.2, 0.0]),
    }


def test_dag_topology() -> None:
    g = _tiny_dag()
    assert g.topo_sort() == ["a", "b", "c"]
    assert g.ancestors("c") == {"a", "b"}
    assert g.descendants("a") == {"b", "c"}
    assert g.adjacency_matrix().shape == (3, 3)


def test_dag_cycle_detection() -> None:
    g = TemporalDAG(
        archetype="TEST",
        nodes=["a", "b"],
        edges=[
            Edge("a", "b", 0.5, LagDistribution("constant", {"value": 1})),
            Edge("b", "a", 0.5, LagDistribution("constant", {"value": 1})),
        ],
        time_unit="day",
        ar_order=1,
    )
    with pytest.raises(ValueError, match="cycle"):
        g.topo_sort()


def test_simulate_shape_and_finiteness() -> None:
    g = _tiny_dag()
    sim = ARSimulator(g, _tiny_cal(), seed=42)
    traj = sim.simulate(n_steps=100)
    assert traj.values.shape == (100, 3)
    assert traj.mask.shape == (100, 3)
    assert np.all(np.isfinite(traj.values))
    assert np.allclose(np.mean(traj.node("a")), 10.0, atol=1.0)


def test_simulate_reproducibility() -> None:
    g = _tiny_dag()
    cal = _tiny_cal()
    a = ARSimulator(g, cal, seed=7).simulate(50)
    b = ARSimulator(g, cal, seed=7).simulate(50)
    np.testing.assert_array_equal(a.values, b.values)


def test_intervention_without_seasonality_or_disruption() -> None:
    """A standalone intervention must not depend on event/season setup."""
    g = _tiny_dag()
    cal = _tiny_cal()
    traj = ARSimulator(g, cal, seed=7).simulate(
        20,
        clamp_node="a",
        clamp_start=5,
    )
    assert np.allclose(traj.node("a")[5:], cal["a"].mean)


def test_disruption_event_apply() -> None:
    ev = DisruptionEvent(
        template_name="t",
        target_node="b",
        injection_time=10,
        severity=0.5,
        severity_kind="multiplicative",
        onset_kind="abrupt",
        onset_duration=0,
        persistence=5,
    )
    assert ev.apply(10.0, 5) == 10.0  # before injection
    assert ev.apply(10.0, 12) == 5.0  # during
    assert ev.apply(10.0, 20) == 10.0  # after


def test_disruption_ramp_onset() -> None:
    ev = DisruptionEvent(
        template_name="t",
        target_node="b",
        injection_time=0,
        severity=2.0,
        severity_kind="additive",
        onset_kind="ramp",
        onset_duration=4,
        persistence=0,
    )
    # ramps from 0 → 2 over 4 steps: at t=0 sev≈0.5, t=3 sev=2.0
    assert ev.apply(0.0, 0) == pytest.approx(0.5)
    assert ev.apply(0.0, 3) == pytest.approx(2.0)


def test_disruption_changes_target() -> None:
    g = _tiny_dag()
    cal = _tiny_cal()
    template = DisruptionTemplate(
        name="b_spike",
        target_node="b",
        severity_kind="multiplicative",
        severity_range=(3.0, 3.0),
        onset_kind="abrupt",
        onset_duration_range=(0, 0),
        persistence_range=(20, 20),
    )
    rng = np.random.default_rng(0)
    ev = sample_event(template, time_range=(40, 40), rng=rng)
    factual = ARSimulator(g, cal, seed=11).simulate(100, disruption_schedule=[ev])
    clean = ARSimulator(g, cal, seed=11).simulate(100)
    # node b should show a clear jump in the injection window
    diff = factual.node("b")[40:60].mean() - clean.node("b")[40:60].mean()
    assert diff > 1.0, f"disruption did not move target node enough: diff={diff}"


def test_counterfactual_rollout_clamps_node() -> None:
    g = _tiny_dag()
    cal = _tiny_cal()
    ev = DisruptionEvent(
        template_name="t",
        target_node="a",
        injection_time=20,
        severity=5.0,
        severity_kind="additive",
        onset_kind="abrupt",
        onset_duration=0,
        persistence=30,
    )
    sim = ARSimulator(g, cal, seed=3)
    factual, cf = counterfactual_rollout(sim, ev, stabilize_node="a", n_steps=100, seed=3)
    # under do(a = mean), node a stays at its mean throughout
    assert np.allclose(cf.node("a"), cal["a"].mean)
    # factual a should be elevated during injection
    assert factual.node("a")[25:45].mean() > cal["a"].mean + 1.0


def test_counterfactual_rollout_respects_intervention_start() -> None:
    g = _tiny_dag()
    cal = _tiny_cal()
    ev = DisruptionEvent(
        template_name="t",
        target_node="a",
        injection_time=20,
        severity=5.0,
        severity_kind="additive",
        onset_kind="abrupt",
        onset_duration=0,
        persistence=30,
    )
    sim = ARSimulator(g, cal, seed=3)
    factual, cf = counterfactual_rollout(
        sim,
        ev,
        stabilize_node="a",
        n_steps=100,
        seed=3,
        intervention_start=25,
    )
    np.testing.assert_allclose(cf.node("a")[:25], factual.node("a")[:25])
    assert np.allclose(cf.node("a")[25:], cal["a"].mean)


def test_compute_loss_avoided_sign() -> None:
    g = _tiny_dag()
    cal = _tiny_cal()
    ev = DisruptionEvent(
        template_name="t",
        target_node="a",
        injection_time=20,
        severity=5.0,
        severity_kind="additive",
        onset_kind="abrupt",
        onset_duration=0,
        persistence=30,
    )
    sim = ARSimulator(g, cal, seed=5)
    factual, cf = counterfactual_rollout(sim, ev, stabilize_node="a", n_steps=80, seed=5)
    loss_fn = lambda traj: float(np.maximum(traj.node("c") - cal["c"].mean, 0).sum())
    y = compute_loss_avoided(factual, cf, loss_fn, horizon=80)
    assert y > 0, "stabilizing the true root cause should reduce downstream loss"


def test_episode_save_load_roundtrip() -> None:
    g = _tiny_dag()
    cal = _tiny_cal()
    ev = DisruptionEvent(
        template_name="t",
        target_node="a",
        injection_time=10,
        severity=2.0,
        severity_kind="multiplicative",
        onset_kind="abrupt",
        onset_duration=0,
        persistence=10,
    )
    sim = ARSimulator(g, cal, seed=1)
    traj = sim.simulate(50, disruption_schedule=[ev])
    ep = Episode(
        archetype="TEST",
        seed=1,
        trajectory=traj,
        event=ev,
        true_dag=g,
        detection_time=15,
        candidate_set=["a", "b"],
        y_labels={"a": 1.2, "b": 0.3},
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ep.npz"
        ep.save(path)
        loaded = Episode.load(path, g)
    np.testing.assert_array_equal(loaded.trajectory.values, traj.values)
    assert loaded.detection_time == 15
    assert loaded.candidate_set == ["a", "b"]
    assert loaded.y_labels == {"a": 1.2, "b": 0.3}


def test_dag_json_roundtrip() -> None:
    g = _tiny_dag()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dag.json"
        g.to_json(path)
        loaded = TemporalDAG.from_json(path)
    assert loaded.nodes == g.nodes
    assert len(loaded.edges) == len(g.edges)
    assert loaded.ar_order == g.ar_order
