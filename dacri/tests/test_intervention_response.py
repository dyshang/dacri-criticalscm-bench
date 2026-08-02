"""Tests for the stochastic intervention-response model (section 5.3)."""
from __future__ import annotations

import numpy as np
import pytest

from dacri.bench.intervention_response import REGIMES, ResponseRegime


def _fn(regime, seed=0):
    return regime.sampler()(np.random.default_rng(seed), 60, 20, "node_x")


def test_schedule_is_zero_before_action_start():
    regime = ResponseRegime("t", 1.0, 0.0, 0.0, delay=5, ramp_steps=1, persistent=True)
    sched = _fn(regime)
    # start=20, delay=5 -> first nonzero at 25
    assert np.all(sched[:25] == 0.0)
    assert sched[25] > 0.0


def test_schedule_bounded_unit_interval():
    for regime in REGIMES:
        for seed in range(5):
            sched = _fn(regime, seed)
            assert sched.min() >= 0.0 and sched.max() <= 1.0


def test_full_clamp_regime_is_deterministic_unit_step():
    sched = _fn(REGIMES[0])  # full_clamp: eff 1.0, no failure, ramp 1
    assert np.all(sched[20:] == 1.0)
    assert np.all(sched[:20] == 0.0)


def test_failure_yields_all_zero():
    # failure_prob 1.0 -> always fails -> no effect
    regime = ResponseRegime("f", 1.0, 0.0, 1.0, delay=0, ramp_steps=1, persistent=True)
    assert np.all(_fn(regime) == 0.0)


def test_ramp_is_monotone_increasing_to_peak():
    regime = ResponseRegime("r", 1.0, 0.0, 0.0, delay=0, ramp_steps=5, persistent=True)
    sched = _fn(regime)
    ramp_region = sched[20:25]
    assert np.all(np.diff(ramp_region) >= -1e-9)
    assert sched[25] == 1.0  # peaked after ramp


def test_temporary_regime_decays_after_duration():
    regime = ResponseRegime(
        "tmp", 1.0, 0.0, 0.0, delay=0, ramp_steps=1, persistent=False,
        duration=5, decay_rate=0.3,
    )
    sched = _fn(regime)
    # box for `duration` steps at full, then strictly decaying
    peak = sched[20]
    late = sched[20 + 5 + 3]
    assert peak == 1.0
    assert 0.0 < late < peak


def test_efficacy_variance_produces_spread():
    regime = ResponseRegime("hv", 0.75, 0.30, 0.0, delay=0, ramp_steps=1, persistent=True)
    peaks = [_fn(regime, s)[20] for s in range(30)]
    assert np.std(peaks) > 0.05  # meaningful spread from the Gaussian efficacy


def test_deterministic_given_same_rng_seed():
    regime = REGIMES[1]
    assert np.array_equal(_fn(regime, 7), _fn(regime, 7))


def test_regime_rejects_invalid_probabilities_and_timing():
    with pytest.raises(ValueError, match="failure_prob"):
        ResponseRegime("bad", 0.5, 0.1, 1.1, 0, 1, True)
    with pytest.raises(ValueError, match="non-negative"):
        ResponseRegime("bad", 0.5, 0.1, 0.0, -1, 1, True)
