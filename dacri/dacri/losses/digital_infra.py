"""Digital Infrastructure loss: priority-weighted downtime."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dacri.bench import Trajectory


@dataclass
class DILoss:
    """L_e = sum_tau w(asset_priority(tau)) * D(tau), D = excess downtime risk."""

    baseline_means: dict[str, float] = field(default_factory=dict)
    priority_floor: float = 1.0  # minimum effective weight

    def __call__(self, traj: Trajectory) -> float:
        dtr_base = self.baseline_means.get("downtime_risk", 0.0)
        ap_base = self.baseline_means.get("asset_priority", 0.0)
        dtr = traj.node("downtime_risk")
        ap = traj.node("asset_priority")
        excess = np.maximum(dtr - dtr_base, 0.0)
        w = np.maximum(ap - ap_base + self.priority_floor, self.priority_floor)
        return float(np.sum(excess * w))
