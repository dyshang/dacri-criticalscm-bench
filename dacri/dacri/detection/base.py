"""Anomaly detector abstract base class."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class AnomalyDetector(ABC):
    """Per-timestep anomaly scorer. Higher score = more anomalous."""

    name: str = "abstract"

    @abstractmethod
    def fit(self, x: np.ndarray, mask: np.ndarray | None = None) -> "AnomalyDetector":
        """Fit on a clean (non-disrupted) trajectory of shape [T, d]."""

    @abstractmethod
    def score(self, x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """Return per-timestep score, shape [T]."""

    def fit_score(self, x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        self.fit(x, mask=mask)
        return self.score(x, mask=mask)

    @staticmethod
    def _validate(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2:
            raise ValueError(f"expected x of shape [T, d], got {x.shape}")
        if x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError(f"expected non-empty x of shape [T, d], got {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("x must contain only finite values")
        return x
