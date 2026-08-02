"""Independent dynamics family: saturating flow with backlog integration.

`ARSimulator` is a linear, stationary, mean-reverting process: deviations
propagate additively through `W_l (x_{t-l} - mu)` and decay through per-node
AR coefficients. Every ranking result in the benchmark is measured inside that
family, which is the external-validity limit reviewers raised.

This is a deliberately different generative mechanism over the *same* graph,
node semantics, and calibration:

  - edge transmission saturates. A large upstream deviation cannot inject an
    unbounded shock downstream; it is limited by a per-edge capacity.
  - memory is an integrator, not an autoregression. Unserved stress
    accumulates in a per-node backlog that drains at a service rate, so the
    system has long-memory, non-stationary excursions rather than exponential
    AR decay.
  - there is no AR self-term at all.

It is not a claim to realism. It is a second family with different structure,
so a policy trained on one can be tested on the other. Agreement across the
two is evidence that a result is not an artifact of linear AR dynamics;
disagreement bounds where the benchmark's conclusions hold.

STATUS: NOT YET USABLE FOR TRANSFER EVALUATION.

The feasibility spike did not converge, for a structural reason documented in
`paper/review/EXTERNAL_VALIDATION_SPIKE.md`. The benchmark's disruption model
is multiplicative (`value * severity`), so a disruption's magnitude depends on
how far a node has already drifted from zero. The AR family supplies that
drift through unbounded linear amplification. A bounded family does not, so
multiplicative disruptions barely register; adding enough self-carryover to
restore the response drives the integrator past unit loop gain and diverges.

Retained because the mechanism is sound and the obstacle is precisely
characterised. Making it usable requires a scale-free disruption model, which
would change the benchmark's own labels and therefore its published numbers.
Do not use it for reported results in its current state.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from .generator import NodeCalibration, Trajectory
from .graph import TemporalDAG


class CapacityFlowSimulator:
    """Saturating-transmission, backlog-integrating supply-chain simulator.

    Constructor signature matches `ARSimulator`, so it drops into
    `counterfactual_rollout` and `build_ranking_dataset` unchanged.
    """

    #: Transmission capacity as a multiple of each node's own observed inflow
    #: variability under undisrupted operation. Normal load passes through
    #: close to linearly; shocks well beyond provisioned capacity are
    #: throttled. Calibrated std is not usable as this scale: the benchmark's
    #: AR dynamics operate far outside their calibrated range, so a
    #: std-derived capacity would throttle ordinary propagation to nothing.
    capacity_sigma: float = 8.0
    #: Backlog retention per step. Sets how long unserved stress persists.
    backlog_retention: float = 0.75
    #: How strongly accumulated backlog feeds back into the observed level.
    backlog_gain: float = 0.6
    #: Work already in the system carries over to the next step. This is not
    #: an AR coefficient: the carry-over enters through the same saturating
    #: service channel as external load, so it is bounded by capacity. Without
    #: it a multiplicative disruption cannot compound, because the benchmark's
    #: disruption model scales with a node's current value.
    self_carryover: float = 0.85

    def __init__(
        self,
        dag: TemporalDAG,
        calibrations: dict[str, NodeCalibration],
        seed: int = 0,
    ):
        self.dag = dag
        self.cal = calibrations
        self.seed = seed
        self._validate()

    def _validate(self) -> None:
        missing = [n for n in self.dag.nodes if n not in self.cal]
        if missing:
            raise KeyError(f"missing calibration for: {missing}")

    def simulate(
        self,
        n_steps: int,
        disruption_schedule: Optional[Iterable] = None,
        clamp_node: Optional[str] = None,
        clamp_strength: float = 1.0,
        clamp_start: int = 0,
    ) -> Trajectory:
        if not 0.0 <= clamp_strength <= 1.0:
            raise ValueError("clamp_strength must be in [0, 1]")
        if clamp_start < 0:
            raise ValueError("clamp_start must be non-negative")

        rng = np.random.default_rng(self.seed)
        nodes = self.dag.nodes
        d = len(nodes)

        means = np.array([self.cal[n].mean for n in nodes])
        stds = np.array([self.cal[n].std for n in nodes])

        edge_lags = [e.lag.sample(rng) for e in self.dag.edges]
        max_edge_lag = max(edge_lags) if edge_lags else 0
        lags_to_adj: dict[int, np.ndarray] = {}
        for i, e in enumerate(self.dag.edges):
            lag = edge_lags[i]
            adj = lags_to_adj.setdefault(lag, np.zeros((d, d)))
            adj[self.dag.node_idx(e.dst), self.dag.node_idx(e.src)] = e.weight

        max_lag = max(1, max_edge_lag)
        # Longer than the AR family's burn-in because it is split into two
        # calibration phases: provisioning, then equilibrium measurement.
        burn_in = max(max_lag * 8, 300)
        provision_end = max_lag + (burn_in - max_lag) // 2
        total = n_steps + burn_in
        x = np.zeros((total, d))
        backlog = np.zeros(d)

        for j, n in enumerate(nodes):
            cal = self.cal[n]
            x[:max_lag, j] = cal.mean + cal.std * rng.normal(0, 1, size=max_lag)

        seasonal_amps = np.array([self.cal[n].seasonal_amp for n in nodes])
        seasonal_phases = np.array([self.cal[n].seasonal_phase for n in nodes])

        events = list(disruption_schedule) if disruption_schedule else []
        clamp_idx = self.dag.node_idx(clamp_node) if clamp_node else None
        clamp_value = self.cal[clamp_node].mean if clamp_node else None

        # Burn-in carries no active disruption, so it is used to calibrate the
        # mechanism in two phases:
        #   1. provisioning  - capacity and service rate from normal load
        #   2. equilibrium   - the steady-state offset the saturating/backlog
        #                      mechanism settles at, which is then removed so
        #                      undisrupted operation sits at the calibrated
        #                      mean. Without this the integrator's positive
        #                      bias dominates and disruption effects vanish
        #                      against structural drift.
        inflow_history: list[np.ndarray] = []
        level_history: list[np.ndarray] = []
        caps: np.ndarray | None = None
        service: np.ndarray | None = None
        offset = np.zeros(d)

        for t in range(max_lag, total):
            eff_t = t - burn_in

            raw_inflow = self.self_carryover * (x[t - 1] - means)
            for lag, adj in lags_to_adj.items():
                if lag <= 0:
                    continue
                raw_inflow += adj @ (x[t - lag] - means)

            if caps is None:
                # Phase 1, provisioning: linear transmission, no backlog yet.
                inflow_history.append(raw_inflow)
                inflow = raw_inflow
                if t + 1 >= provision_end:
                    observed = np.stack(inflow_history, axis=0)
                    caps = np.maximum(
                        observed.std(axis=0) * self.capacity_sigma, 1e-9
                    )
                    service = np.maximum(observed, 0.0).mean(axis=0)
            else:
                assert service is not None
                # Saturating transmission: load beyond provisioned capacity is
                # throttled instead of passed through linearly.
                inflow = caps * np.tanh(raw_inflow / caps)
                # Backlog integrator: load above the provisioned service rate
                # accumulates and drains slowly, giving long-memory excursions
                # rather than the AR family's exponential decay.
                backlog = (
                    self.backlog_retention * backlog
                    + np.maximum(inflow - service, 0.0)
                )

            seasonal_term = np.zeros(d)
            if self.dag.seasonal_period:
                seasonal_term = seasonal_amps * np.sin(
                    2.0 * np.pi * eff_t / self.dag.seasonal_period + seasonal_phases
                )

            # Scaling backlog by (1 - retention) keeps the steady-state
            # contribution equal to backlog_gain * inflow, so the two families
            # sit on comparable scales despite different mechanisms.
            x[t] = (
                means
                - offset
                + inflow
                + self.backlog_gain * (1.0 - self.backlog_retention) * backlog
                + seasonal_term
                + stds * rng.normal(0, 1, size=d)
            )

            # Phase 2, equilibrium: once the mechanism is running, measure the
            # steady-state deviation it settles at and remove it, so the
            # undisrupted process is centred on the calibrated mean.
            if caps is not None and t < burn_in:
                level_history.append(x[t] - means)
                if t + 1 == burn_in and level_history:
                    settled = np.stack(level_history[len(level_history) // 2:], axis=0)
                    offset = settled.mean(axis=0)

            if events:
                for ev in events:
                    node_idx = self.dag.node_idx(ev.target_node)
                    x[t, node_idx] = ev.apply(x[t, node_idx], eff_t)

            if clamp_idx is not None and eff_t >= clamp_start:
                assert clamp_value is not None
                x[t, clamp_idx] = (
                    (1.0 - clamp_strength) * x[t, clamp_idx]
                    + clamp_strength * clamp_value
                )
                # A clamped node stops accumulating backlog; otherwise the
                # integrator would keep re-injecting stress the operator has
                # already removed.
                backlog[clamp_idx] *= (1.0 - clamp_strength)

        values = x[burn_in:].copy()
        mask = np.ones_like(values, dtype=bool)
        for j, n in enumerate(nodes):
            rate = self.cal[n].miss_rate
            if rate > 0:
                mask[:, j] = rng.random(values.shape[0]) >= rate

        return Trajectory(
            values=values,
            mask=mask,
            node_order=list(nodes),
            time_unit=self.dag.time_unit,
        )
