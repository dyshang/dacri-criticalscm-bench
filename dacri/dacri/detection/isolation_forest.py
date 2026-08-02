"""IsolationForest joint-density detector (§5.1)."""
from __future__ import annotations

from typing import Literal

import numpy as np

from .base import AnomalyDetector


class IsolationForestDetector(AnomalyDetector):
    name = "isolation_forest"

    def __init__(
        self,
        n_estimators: int = 100,
        contamination: float | Literal["auto"] = "auto",
        random_state: int = 0,
    ) -> None:
        from sklearn.ensemble import IsolationForest

        self._model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,  # type: ignore[arg-type]  # sklearn stub omits float overload
            random_state=random_state,
        )

    def fit(self, x: np.ndarray, mask: np.ndarray | None = None) -> "IsolationForestDetector":
        """Fit Isolation Forest on clean trajectory x of shape [T, d].

        Note: `mask` is accepted for interface compatibility but is not used here.
        Values are always finite in the generated trajectories; missing positions
        are tracked in Trajectory.mask and are not NaN in the values array.
        """
        x = self._validate(x)
        self._model.fit(x)
        return self

    def score(self, x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """Return per-timestep anomaly scores (higher = more anomalous)."""
        x = self._validate(x)
        return -self._model.score_samples(x)
