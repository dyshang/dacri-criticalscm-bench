"""Stochastic intervention-response model (action plan section 5.3).

The benchmark's default intervention is a deterministic hard clamp. Reviewers
asked whether the policy conclusions survive more realistic action responses:
efficacy that varies by attempt, outright failure, delay, gradual ramp-up, and
post-action decay. This module turns those factors into a per-timestep clamp
strength schedule consumable by ``ARSimulator.simulate(clamp_schedule=...)``.

The realized response follows

    strength(tau) = success * efficacy * ramp(tau) * window(tau)

for tau = t - start, with tau < 0 giving zero. ``success`` is a Bernoulli
draw, ``efficacy`` a clipped Gaussian, ``ramp`` a linear rise over
``ramp_steps``, and ``window`` either persistent (1 after ramp) or a temporary
box of length ``duration`` followed by exponential decay.

These distributions are assumption stress tests, not calibrated real-world
values, and must be labeled as such.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ResponseRegime:
    name: str
    efficacy_mean: float
    efficacy_std: float
    failure_prob: float
    delay: int
    ramp_steps: int
    persistent: bool
    duration: int = 0          # only used when not persistent
    decay_rate: float = 0.0    # exponential decay after the box, per step

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must be non-empty")
        if not 0.0 <= self.efficacy_mean <= 1.0:
            raise ValueError("efficacy_mean must be in [0, 1]")
        if self.efficacy_std < 0.0:
            raise ValueError("efficacy_std must be non-negative")
        if not 0.0 <= self.failure_prob <= 1.0:
            raise ValueError("failure_prob must be in [0, 1]")
        if self.delay < 0 or self.ramp_steps < 0 or self.duration < 0:
            raise ValueError("delay, ramp_steps, and duration must be non-negative")
        if self.decay_rate < 0.0:
            raise ValueError("decay_rate must be non-negative")

    def sampler(self):
        """Return an ``intervention_response_fn`` for ``build_ranking_dataset``.

        Signature: ``(rng, n_steps, start, candidate) -> np.ndarray`` giving a
        per-step strength schedule in [0, 1]. ``start`` already includes the
        harness detection time; this model adds its own action delay on top.
        """
        regime = self

        def fn(rng: np.random.Generator, n_steps: int, start: int, candidate: str) -> np.ndarray:
            if n_steps < 0 or start < 0:
                raise ValueError("n_steps and start must be non-negative")
            schedule = np.zeros(n_steps, dtype=float)
            # Attempt failure: no realized effect, but the caller still charges
            # cost, so a failed action is strictly worse than not acting.
            if rng.random() < regime.failure_prob:
                return schedule

            efficacy = float(
                np.clip(rng.normal(regime.efficacy_mean, regime.efficacy_std), 0.0, 1.0)
            )
            if efficacy <= 0.0:
                return schedule

            act_start = start + regime.delay
            for t in range(act_start, n_steps):
                tau = t - act_start
                ramp = min(1.0, (tau + 1) / regime.ramp_steps) if regime.ramp_steps > 0 else 1.0
                if regime.persistent:
                    window = 1.0
                else:
                    if tau < regime.duration:
                        window = 1.0
                    elif regime.decay_rate > 0.0:
                        window = float(np.exp(-regime.decay_rate * (tau - regime.duration)))
                    else:
                        window = 0.0
                schedule[t] = efficacy * ramp * window
            return schedule

        return fn


# Named regimes for the stratified stress test. full_clamp reproduces the
# benchmark default and is the retention denominator.
REGIMES = [
    ResponseRegime("full_clamp", 1.00, 0.00, 0.00, 0, 1, True),
    ResponseRegime("moderate", 0.75, 0.15, 0.10, 5, 3, True),
    ResponseRegime("weak_temporary", 0.50, 0.15, 0.25, 10, 5, False, duration=10, decay_rate=0.2),
    ResponseRegime("high_variance", 0.75, 0.30, 0.10, 5, 3, True),
    ResponseRegime("failure_heavy", 0.75, 0.10, 0.25, 0, 1, True),
]
