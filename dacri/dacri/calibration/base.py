"""Shared helpers: AR(p) fitting, disruption library loading, defaults."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from dacri.bench import DisruptionTemplate, NodeCalibration, TemporalDAG
from dacri.utils import load_yaml


def fit_ar(series: np.ndarray, p: int) -> tuple[float, list[float], float]:
    """Yule-Walker AR(p) estimator. Returns (mean, ar_coeffs, residual_std)."""
    s = np.asarray(series, dtype=float)
    s = s[np.isfinite(s)]
    if len(s) < p + 5:
        return float(s.mean() if len(s) else 0.0), [0.0] * p, float(s.std() if len(s) else 1.0)

    mean = float(s.mean())
    centered = s - mean
    n = len(centered)
    autocov = np.array([float((centered[: n - k] * centered[k:]).sum() / n) for k in range(p + 1)])

    if p == 0:
        return mean, [], float(np.sqrt(max(autocov[0], 1e-9)))

    R = np.array([[autocov[abs(i - j)] for j in range(p)] for i in range(p)])
    try:
        phi = np.linalg.solve(R + np.eye(p) * 1e-9, autocov[1:])
    except np.linalg.LinAlgError:
        phi = np.zeros(p)
    resid_var = max(float(autocov[0] - phi @ autocov[1:]), 1e-9)
    return mean, list(phi), float(np.sqrt(resid_var))


def fit_calibration(
    data: dict[str, np.ndarray],
    dag: TemporalDAG,
    miss_rates: dict[str, float] | None = None,
) -> dict[str, NodeCalibration]:
    """Fit per-node calibration from observed series. Missing nodes get defaults."""
    miss_rates = miss_rates or {}
    out: dict[str, NodeCalibration] = {}
    for node in dag.nodes:
        if node in data and len(data[node]) > dag.ar_order + 5:
            mean, ar, std = fit_ar(data[node], dag.ar_order)
        else:
            mean, ar, std = 0.0, [0.0] * dag.ar_order, 1.0
        out[node] = NodeCalibration(
            name=node,
            mean=mean,
            std=std,
            ar_coeffs=ar,
            miss_rate=miss_rates.get(node, 0.0),
        )
    return out


def default_node_calibration(
    dag: TemporalDAG,
    overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, NodeCalibration]:
    """Sensible defaults for development before real data is loaded."""
    overrides = overrides or {}
    out: dict[str, NodeCalibration] = {}
    for n in dag.nodes:
        params = {
            "mean": 1.0,
            "std": 0.1,
            "ar_coeffs": [0.4] + [0.0] * (dag.ar_order - 1),
            "seasonal_amp": 0.0,
            "seasonal_phase": 0.0,
            "miss_rate": 0.0,
        }
        if n in overrides:
            params.update(overrides[n])
        out[n] = NodeCalibration(name=n, **params)
    return out


def load_disruption_library(path: str | Path) -> list[DisruptionTemplate]:
    raw = load_yaml(path)
    templates: list[DisruptionTemplate] = []
    for t in raw.get("templates", []):
        templates.append(
            DisruptionTemplate(
                name=t["name"],
                target_node=t["target_node"],
                severity_kind=t["severity_kind"],
                severity_range=tuple(t["severity_range"]),
                onset_kind=t["onset_kind"],
                onset_duration_range=tuple(t["onset_duration_range"]),
                persistence_range=tuple(t["persistence_range"]),
            )
        )
    return templates
