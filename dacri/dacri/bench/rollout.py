"""Paired counterfactual rollout for Y_{i,e} labels."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .disruption import DisruptionEvent
from .generator import ARSimulator, Trajectory


def counterfactual_rollout(
    simulator: ARSimulator,
    event: DisruptionEvent,
    stabilize_node: str | None,
    n_steps: int,
    seed: int,
    intervention_strength: float = 1.0,
    intervention_start: int = 0,
    intervention_schedule: np.ndarray | None = None,
) -> tuple[Trajectory, Trajectory]:
    """Return (factual, counterfactual) under the same stochastic realization.

    Operational definition of the intervention do(stabilize i) as defined in §III-C.
    The counterfactual re-runs the exact same generator (same noise seed, same
    disruption schedule) but with candidate `i` held fixed at its calibrated
    baseline mean mu_i = cal[i].mean at every timestep.

    This is a 'hard' intervention (clamping) that overrides node i's dynamics,
    parents, seasonality, and any disruption targeting i. Because seeds are
    identical, the difference in downstream loss Y_{i,e} is purely the effect
    of this intervention, allowing for a precise 'Scenario-based counterfactual
    analysis' without the need for a full stochastic programming solver.
    """
    # Rebuild through type(simulator) rather than ARSimulator by name, so an
    # alternative dynamics family rolls out under its own mechanism. Identical
    # behaviour for ARSimulator.
    simulator_class = type(simulator)
    sim_f = simulator_class(simulator.dag, simulator.cal, seed=seed)
    factual = sim_f.simulate(n_steps, disruption_schedule=[event], clamp_node=None)

    sim_c = simulator_class(simulator.dag, simulator.cal, seed=seed)
    counterfactual = sim_c.simulate(
        n_steps,
        disruption_schedule=[event],
        clamp_node=stabilize_node,
        clamp_strength=intervention_strength,
        clamp_start=intervention_start,
        clamp_schedule=intervention_schedule,
    )
    return factual, counterfactual


def compute_loss_avoided(
    factual: Trajectory,
    counterfactual: Trajectory,
    loss_fn: Callable[[Trajectory], float],
    horizon: int | None = None,
    start: int = 0,
) -> float:
    """Loss avoided over [start, horizon).

    `start` defaults to 0 (full trajectory) for backward compatibility, but the
    ranking harness passes the disruption injection time so that the loss-avoided
    numerator is measured over the same window as the no-action-loss denominator
    (otherwise pre-injection burn-in inflates the avoided-loss estimate).
    """
    if horizon is not None or start:
        end = horizon if horizon is not None else len(factual.values)
        factual = factual.slice(start, end)
        counterfactual = counterfactual.slice(start, end)
    return float(loss_fn(factual) - loss_fn(counterfactual))
