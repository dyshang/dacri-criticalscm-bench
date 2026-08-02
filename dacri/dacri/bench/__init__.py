"""Toy CriticalSCM-Bench stub. Same interface as the real §6 bench."""

from .graph import TemporalDAG, Edge, LagDistribution
from .generator import ARSimulator, NodeCalibration, Trajectory
from .disruption import DisruptionTemplate, DisruptionEvent, sample_event
from .rollout import counterfactual_rollout, compute_loss_avoided
from .episode import Episode

__all__ = [
    "TemporalDAG",
    "Edge",
    "LagDistribution",
    "ARSimulator",
    "NodeCalibration",
    "Trajectory",
    "DisruptionTemplate",
    "DisruptionEvent",
    "sample_event",
    "counterfactual_rollout",
    "compute_loss_avoided",
    "Episode",
]
