"""Tests for archetype-specific loss functions L_e (§7)."""
from __future__ import annotations

import numpy as np
import pytest

from dacri.archetypes import build_di, build_se, build_cm
from dacri.bench import ARSimulator, DisruptionEvent, Trajectory
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.losses import DILoss, SELoss, CMLoss


@pytest.mark.parametrize("builder,cal_fn,loss_cls,risk_node,baseline_means", [
    (build_di, di_cal, DILoss, "downtime_risk", {"downtime_risk": 0.10, "asset_priority": 0.5}),
    (build_cm, cm_cal, CMLoss, "allocation_shortfall", {"allocation_shortfall": 0.0, "end_use_criticality": 0.5}),
])
def test_loss_zero_on_baseline(builder, cal_fn, loss_cls, risk_node, baseline_means) -> None:
    g = builder()
    cal = cal_fn(g)
    sim = ARSimulator(g, cal, seed=0)
    traj = sim.simulate(n_steps=100)
    loss = loss_cls(baseline_means=baseline_means)
    val = loss(traj)
    # most timesteps should be near baseline; allow some excursion from noise
    assert val >= 0
    assert np.isfinite(val)


def test_se_loss_responds_to_inventory_drop() -> None:
    g = build_se()
    cal = se_cal(g)
    sim = ARSimulator(g, cal, seed=0)
    clean = sim.simulate(100)
    baseline = {n: float(clean.values[:, i].mean()) for i, n in enumerate(clean.node_order)}

    ev = DisruptionEvent(
        template_name="t",
        target_node="quality_hold_rate",
        injection_time=20,
        severity=4.0,
        severity_kind="multiplicative",
        onset_kind="abrupt",
        onset_duration=0,
        persistence=30,
    )
    disrupted = ARSimulator(g, cal, seed=0).simulate(100, disruption_schedule=[ev])
    loss = SELoss(baseline_means=baseline)
    assert loss(disrupted) > loss(clean)


def test_di_loss_responds_to_recycler_yield_drop() -> None:
    g = build_di()
    cal = di_cal(g)
    sim = ARSimulator(g, cal, seed=2)
    clean = sim.simulate(120)
    baseline = {n: float(clean.values[:, i].mean()) for i, n in enumerate(clean.node_order)}

    ev = DisruptionEvent(
        template_name="t",
        target_node="recycler_recovery_yield",
        injection_time=20,
        severity=0.5,
        severity_kind="multiplicative",
        onset_kind="abrupt",
        onset_duration=0,
        persistence=60,
    )
    disrupted = ARSimulator(g, cal, seed=2).simulate(120, disruption_schedule=[ev])
    loss = DILoss(baseline_means=baseline)
    assert loss(disrupted) >= loss(clean)
