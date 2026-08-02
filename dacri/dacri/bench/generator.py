"""AR(p) generator with seasonal terms, edge propagation, and missingness."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

from .graph import TemporalDAG


@dataclass
class NodeCalibration:
    name: str
    mean: float
    std: float
    ar_coeffs: list[float]
    seasonal_amp: float = 0.0
    seasonal_phase: float = 0.0
    miss_rate: float = 0.0

    def __post_init__(self) -> None:
        # rescale ar coeffs if unstable
        s = sum(abs(c) for c in self.ar_coeffs)
        if s >= 1.0:
            self.ar_coeffs = [c * 0.95 / s for c in self.ar_coeffs]


@dataclass
class Trajectory:
    values: np.ndarray  # [T, d]
    mask: np.ndarray  # [T, d] bool, True = observed
    node_order: list[str]
    time_unit: str

    @property
    def n_steps(self) -> int:
        return int(self.values.shape[0])

    @property
    def n_nodes(self) -> int:
        return int(self.values.shape[1])

    def node(self, name: str) -> np.ndarray:
        return self.values[:, self.node_order.index(name)]

    def slice(self, start: int, end: int) -> "Trajectory":
        return Trajectory(
            values=self.values[start:end].copy(),
            mask=self.mask[start:end].copy(),
            node_order=list(self.node_order),
            time_unit=self.time_unit,
        )


class ARSimulator:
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
        for cal in self.cal.values():
            if len(cal.ar_coeffs) != self.dag.ar_order:
                raise ValueError(
                    f"node {cal.name}: ar_coeffs length {len(cal.ar_coeffs)} "
                    f"!= ar_order {self.dag.ar_order}"
                )

    def simulate(
        self,
        n_steps: int,
        disruption_schedule: Optional[Iterable] = None,
        clamp_node: Optional[str] = None,
        clamp_strength: float = 1.0,
        clamp_start: int = 0,
        clamp_schedule: Optional[np.ndarray] = None,
    ) -> Trajectory:
        """Simulate the AR(p) supply chain. Vectorized across nodes.

        ``clamp_schedule``, when given, is a per-effective-timestep array of
        intervention strengths in [0, 1]. It replaces the constant
        ``clamp_strength``/``clamp_start`` pair and lets a caller model a
        stochastic, ramping, or decaying intervention response. When omitted,
        the constant-strength behaviour is unchanged.
        """
        if not 0.0 <= clamp_strength <= 1.0:
            raise ValueError("clamp_strength must be in [0, 1]")
        if clamp_start < 0:
            raise ValueError("clamp_start must be non-negative")
        if clamp_schedule is not None:
            clamp_schedule = np.clip(np.asarray(clamp_schedule, dtype=float), 0.0, 1.0)

        rng = np.random.default_rng(self.seed)
        nodes = self.dag.nodes
        d = len(nodes)

        # 1. Precompute static parameters and matrices
        means = np.array([self.cal[n].mean for n in nodes])
        stds = np.array([self.cal[n].std for n in nodes])

        # AR coefficients matrix: [lag, d] (Phi_k is diagonal)
        ar_coeffs = np.zeros((self.dag.ar_order, d))
        for j, n in enumerate(nodes):
            ar_coeffs[:, j] = self.cal[n].ar_coeffs

        # Lagged adjacency matrices: [lag] -> [d, d]
        edge_lags = [e.lag.sample(rng) for e in self.dag.edges]
        max_edge_lag = max(edge_lags) if edge_lags else 0
        lags_to_adj = {}
        for i, e in enumerate(self.dag.edges):
            lag = edge_lags[i]
            if lag not in lags_to_adj:
                lags_to_adj[lag] = np.zeros((d, d))
            lags_to_adj[lag][self.dag.node_idx(e.dst), self.dag.node_idx(e.src)] = e.weight

        max_lag = max(self.dag.ar_order, max_edge_lag)
        burn_in = max(max_lag * 4, 50)
        total = n_steps + burn_in
        x = np.zeros((total, d))

        # 2. Initialize burn-in head
        for j, n in enumerate(nodes):
            cal = self.cal[n]
            x[:max_lag, j] = cal.mean + cal.std * rng.normal(0, 1, size=max_lag)

        # 3. Seasonal components
        seasonal_amps = np.array([self.cal[n].seasonal_amp for n in nodes])
        seasonal_phases = np.array([self.cal[n].seasonal_phase for n in nodes])

        # 4. Simulation Loop (Vectorized per timestep)
        events = list(disruption_schedule) if disruption_schedule else []
        clamp_idx = self.dag.node_idx(clamp_node) if clamp_node else None
        clamp_value = self.cal[clamp_node].mean if clamp_node else None

        for t in range(max_lag, total):
            eff_t = t - burn_in

            # AR term: Phi_k * (x_{t-k} - mu)
            ar_term = np.zeros(d)
            for k in range(1, self.dag.ar_order + 1):
                ar_term += ar_coeffs[k - 1] * (x[t - k] - means)

            # Edge propagation term: W_l * (x_{t-l} - mu)
            edge_term = np.zeros(d)
            for lag, adj in lags_to_adj.items():
                if lag > 0:
                    edge_term += adj @ (x[t - lag] - means)

            # Seasonal term
            seasonal_term = np.zeros(d)
            if self.dag.seasonal_period:
                seasonal_term = seasonal_amps * np.sin(
                    2.0 * np.pi * eff_t / self.dag.seasonal_period + seasonal_phases
                )

            # Realize step: mu + AR + Edges + Seasonal + Noise
            x[t] = means + ar_term + edge_term + seasonal_term + stds * rng.normal(0, 1, size=d)

            # Disruption events (applied per node)
            if events:
                for ev in events:
                    node_idx = self.dag.node_idx(ev.target_node)
                    x[t, node_idx] = ev.apply(x[t, node_idx], eff_t)

            # Intervention do(stabilize i). Callers choose the action time with
            # clamp_start and can model partial effects with clamp_strength, or
            # supply a full per-step strength schedule for stochastic responses.
            if clamp_idx is not None:
                if clamp_schedule is not None:
                    strength = (
                        float(clamp_schedule[eff_t])
                        if 0 <= eff_t < len(clamp_schedule)
                        else 0.0
                    )
                elif eff_t >= clamp_start:
                    strength = clamp_strength
                else:
                    strength = 0.0
                if strength > 0.0:
                    assert clamp_value is not None
                    x[t, clamp_idx] = (
                        (1.0 - strength) * x[t, clamp_idx]
                        + strength * clamp_value
                    )

        # 5. Post-simulation slicing and missingness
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
