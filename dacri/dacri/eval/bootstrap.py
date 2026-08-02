"""Bootstrap confidence intervals."""
from __future__ import annotations

from typing import Callable

import numpy as np


def bootstrap_ci(
    samples: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.median,
    n_resamples: int = 10_000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (point, lower, upper) for statistic(samples)."""
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    if not 0.0 < ci < 1.0:
        raise ValueError("ci must be between 0 and 1")
    samples = np.asarray(samples, dtype=float)
    samples = samples[np.isfinite(samples)]
    if len(samples) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(samples)
    stats = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        stats[i] = statistic(samples[rng.integers(0, n, size=n)])
    point = float(statistic(samples))
    lo = float(np.quantile(stats, (1 - ci) / 2))
    hi = float(np.quantile(stats, (1 + ci) / 2))
    return point, lo, hi


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.median,
    n_resamples: int = 10_000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (point, lo, hi) for statistic(a - b). Pairs are kept aligned during resampling."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    diff = a - b
    return bootstrap_ci(diff, statistic=statistic, n_resamples=n_resamples, ci=ci, seed=seed)
