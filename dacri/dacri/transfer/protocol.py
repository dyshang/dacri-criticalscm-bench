"""§7.6 cross-archetype transfer: inverse-CDF feature alignment + lag/loss rescaling."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass
class SchemaTransfer:
    """Renormalize target-archetype features/lags/Y to source-archetype distribution."""

    feature_classes: dict[str, list[str]] = field(default_factory=dict)
    _source_quantiles: dict[str, np.ndarray] = field(default_factory=dict, init=False)
    _source_y_mean: float = field(default=0.0, init=False)
    _source_y_std: float = field(default=1.0, init=False)
    _source_median_lag: float = field(default=1.0, init=False)

    def fit_source(
        self,
        source_features: pd.DataFrame,
        source_y: np.ndarray,
        source_lags: Iterable[float],
    ) -> None:
        for col in source_features.columns:
            vals = source_features[col].dropna().values
            if len(vals) == 0:
                continue
            self._source_quantiles[col] = np.sort(vals.astype(float))
        self._source_y_mean = float(np.mean(source_y))
        self._source_y_std = float(np.std(source_y) + 1e-9)
        lags = np.asarray(list(source_lags), dtype=float)
        self._source_median_lag = float(np.median(lags)) if len(lags) else 1.0

    def transform_target_features(self, target_features: pd.DataFrame) -> pd.DataFrame:
        """Map target column values to source-equivalent values via shared rank."""
        out = target_features.copy()
        for col in target_features.columns:
            if col not in self._source_quantiles:
                continue
            ranks = target_features[col].rank(pct=True, method="average").to_numpy()
            source_sorted = self._source_quantiles[col]
            if len(source_sorted) < 2:
                continue
            idx = np.clip(
                (ranks * (len(source_sorted) - 1)).astype(int),
                0,
                len(source_sorted) - 1,
            )
            out[col] = source_sorted[idx]
        return out

    def rescale_lags(self, target_lags: np.ndarray, target_median_lag: float) -> np.ndarray:
        scale = self._source_median_lag / max(target_median_lag, 1e-9)
        return np.asarray(target_lags, dtype=float) * scale

    def rescale_y(self, target_y: np.ndarray) -> np.ndarray:
        target_y = np.asarray(target_y, dtype=float)
        if len(target_y) == 0:
            return target_y
        t_mean = float(np.mean(target_y))
        t_std = float(np.std(target_y) + 1e-9)
        z = (target_y - t_mean) / t_std
        return z * self._source_y_std + self._source_y_mean
