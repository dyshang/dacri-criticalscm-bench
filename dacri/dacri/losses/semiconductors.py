"""Semiconductors loss: alpha * shortage + beta * production-delay."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dacri.bench import Trajectory


@dataclass
class SELoss:
    """L_e = alpha * S_short + beta * D_delay, normalized at product-priority median."""

    baseline_means: dict[str, float] = field(default_factory=dict)
    alpha: float = 1.0
    beta: float = 1.0

    def __call__(self, traj: Trajectory) -> float:
        ci_base = self.baseline_means.get("component_inventory", 0.0)
        pdl_base = self.baseline_means.get("production_delay", 0.0)
        pp_base = self.baseline_means.get("product_priority", 0.0)
        ci = traj.node("component_inventory")
        pdl = traj.node("production_delay")
        pp = traj.node("product_priority")
        shortage = np.maximum(ci_base - ci, 0.0)
        delay = np.maximum(pdl - pdl_base, 0.0)
        # product-priority gating: median-centered weight
        w = np.maximum(pp - pp_base + 1.0, 1.0)
        return float(self.alpha * np.sum(shortage * w) + self.beta * np.sum(delay * w))
