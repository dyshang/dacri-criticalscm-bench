"""EWMA with median-absolute-deviation scaling (univariate floor of §5.1)."""
from __future__ import annotations

import numpy as np

from .base import AnomalyDetector


class EWMADetector(AnomalyDetector):
    name = "ewma_mad"

    def __init__(self, alpha: float = 0.1, eps: float = 1e-6) -> None:
        self.alpha = alpha
        self.eps = eps
        self._mu: np.ndarray | None = None
        self._mad: np.ndarray | None = None

    def fit(self, x: np.ndarray, mask: np.ndarray | None = None) -> "EWMADetector":
        """Fit per-node median and MAD on clean trajectory x of shape [T, d].

        Note: `mask` is accepted for interface compatibility but is not used here.
        The trajectory generator ensures values are always finite; missing positions
        are tracked separately in Trajectory.mask and are not set to NaN in values.
        """
        x = self._validate(x)
        self._mu = np.median(x, axis=0)
        self._mad = np.median(np.abs(x - self._mu), axis=0) * 1.4826 + self.eps
        return self

    def _ewma(self, x: np.ndarray) -> np.ndarray:
        a = self.alpha
        out = np.empty_like(x)
        out[0] = x[0]
        for t in range(1, x.shape[0]):
            out[t] = a * x[t] + (1.0 - a) * out[t - 1]
        return out

    def score(self, x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if self._mu is None or self._mad is None:
            raise RuntimeError("fit() before score()")
        x = self._validate(x)
        if x.shape[1] != self._mu.shape[0]:
            raise ValueError(
                f"feature count mismatch: fitted {self._mu.shape[0]}, got {x.shape[1]}"
            )
        ewma = self._ewma(x)
        z = np.abs(ewma - self._mu) / self._mad
        return z.max(axis=1)
