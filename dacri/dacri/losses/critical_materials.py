"""Critical Materials loss: criticality-weighted shortage."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dacri.bench import Trajectory


@dataclass
class CMLoss:
    """L_e = sum_u p(u) * S_short(u). End_use_criticality acts as p(u) gate."""

    baseline_means: dict[str, float] = field(default_factory=dict)
    priority_floor: float = 1.0

    def __call__(self, traj: Trajectory) -> float:
        as_base = self.baseline_means.get("allocation_shortfall", 0.0)
        euc_base = self.baseline_means.get("end_use_criticality", 0.0)
        asf = traj.node("allocation_shortfall")
        euc = traj.node("end_use_criticality")
        shortage = np.maximum(asf - as_base, 0.0)
        w = np.maximum(euc - euc_base + self.priority_floor, self.priority_floor)
        return float(np.sum(shortage * w))
