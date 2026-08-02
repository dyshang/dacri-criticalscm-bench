"""Tests for §8.1 utilities."""
from __future__ import annotations

import numpy as np
import pytest

from dacri.eval import (
    bootstrap_ci,
    calibrate_threshold,
    count_threshold_crossings,
    derive_seed,
    first_crossing,
    lead_time,
    paired_bootstrap_ci,
    set_global_seed,
    split_episodes,
)


def test_set_global_seed_is_idempotent() -> None:
    set_global_seed(7)
    a = np.random.rand(5)
    set_global_seed(7)
    b = np.random.rand(5)
    np.testing.assert_array_equal(a, b)


def test_derive_seed_deterministic_and_distinct() -> None:
    assert derive_seed(1, "a") == derive_seed(1, "a")
    assert derive_seed(1, "a") != derive_seed(1, "b")
    assert derive_seed(1, "a") != derive_seed(2, "a")


def test_split_episodes_partitions_correctly() -> None:
    eps = list(range(100))
    tr, va, te = split_episodes(eps, 0.6, 0.2, 0.2, seed=0)
    assert len(tr) == 60 and len(va) == 20 and len(te) == 20
    assert set(tr) | set(va) | set(te) == set(eps)
    assert set(tr).isdisjoint(va)
    assert set(tr).isdisjoint(te)


def test_split_episodes_rejects_bad_fractions() -> None:
    with pytest.raises(ValueError):
        split_episodes(list(range(10)), 0.5, 0.3, 0.3)


def test_bootstrap_ci_covers_known_median() -> None:
    rng = np.random.default_rng(0)
    samples = rng.normal(5.0, 1.0, 500)
    point, lo, hi = bootstrap_ci(samples, statistic=np.median, n_resamples=2000, seed=0)
    assert lo < 5.0 < hi
    assert abs(point - 5.0) < 0.2


def test_bootstrap_ci_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="n_resamples"):
        bootstrap_ci(np.array([1.0]), n_resamples=0)
    with pytest.raises(ValueError, match="ci"):
        bootstrap_ci(np.array([1.0]), ci=1.0)


def test_paired_bootstrap_ci_sign() -> None:
    a = np.array([3.0, 4.0, 5.0, 6.0, 7.0])
    b = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    point, lo, hi = paired_bootstrap_ci(a, b, n_resamples=2000, seed=0)
    assert point == pytest.approx(2.0)
    assert lo > 0  # paired diff is consistently positive


def test_first_crossing() -> None:
    s = np.array([0.1, 0.2, 0.9, 0.95, 0.3, 0.99])
    assert first_crossing(s, 0.5) == 2
    assert first_crossing(s, 0.5, after=3) == 3
    assert first_crossing(s, 0.99) == 5
    assert first_crossing(s, 1.5) is None
    with pytest.raises(ValueError, match="after"):
        first_crossing(s, 0.5, after=-1)


def test_lead_time() -> None:
    assert lead_time(20, 30) == 10.0
    assert lead_time(35, 30) == -5.0
    assert np.isnan(lead_time(None, 30))


def test_calibrate_threshold_meets_far_budget() -> None:
    rng = np.random.default_rng(1)
    clean = rng.normal(0.0, 1.0, 3000)
    # FAR budget: 1 event per "month" of 30 steps -> 100 expected crossings allowed
    th = calibrate_threshold(clean, far_per_month=1.0, steps_per_month=30)
    crossings = count_threshold_crossings(clean, th)
    months = len(clean) / 30
    assert crossings <= int(1.0 * months) + 1


def test_count_threshold_crossings_respects_refractory() -> None:
    s = np.array([0, 1, 1, 0, 1, 1, 1, 0, 1], dtype=float)
    assert count_threshold_crossings(s, 0.5, refractory=1) == 3
    assert count_threshold_crossings(s, 0.5, refractory=4) == 2
    with pytest.raises(ValueError, match="refractory"):
        count_threshold_crossings(s, 0.5, refractory=0)
