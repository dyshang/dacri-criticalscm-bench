"""SECOM (UCI) calibration for the Semiconductor archetype (§7.2)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dacri.bench import TemporalDAG
from .base import fit_calibration, default_node_calibration


SECOM_DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom.data"
SECOM_LABEL_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom_labels.data"


def fetch(out_dir: str | Path) -> tuple[Path, Path]:
    import requests

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = out_dir / "secom.data"
    label_path = out_dir / "secom_labels.data"
    for url, p in [(SECOM_DATA_URL, data_path), (SECOM_LABEL_URL, label_path)]:
        if p.exists():
            continue
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        p.write_bytes(resp.content)
    return data_path, label_path


def load(data_path: str | Path, label_path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(data_path, sep=r"\s+", header=None, engine="python")
    labels = pd.read_csv(label_path, sep=r"\s+", header=None, engine="python")
    y = labels.iloc[:, 0].astype(int).rename("label")  # 1 = pass, -1 = fail
    return df, y


def aggregate_to_schema(
    df: pd.DataFrame,
    y: pd.Series,
    top_k_per_dim: int = 30,
) -> pd.DataFrame:
    """Aggregate 590 sensor channels into 3 schema-level variables (PY / QHR / RY).

    Strategy: rank columns by variance, take top-k for each schema dimension after
    stratifying by correlation with the pass/fail label. PY ← top-variance columns
    most correlated with pass; QHR ← top with fail; RY ← residual.
    """
    df_clean = df.apply(lambda c: c.fillna(c.median()), axis=0)
    z = (df_clean - df_clean.mean()) / (df_clean.std() + 1e-9)
    # correlation with label (1=pass, -1=fail)
    corr = pd.Series(
        z.apply(lambda c: c.corr(y.astype(float)), axis=0),
        dtype=float,
    ).fillna(0.0)
    var = pd.Series(
        np.asarray(df_clean.var(axis=0), dtype=float),
        index=df_clean.columns,
        dtype=float,
    ).fillna(0.0)

    rank_score = corr.abs() * np.sqrt(var)
    top = rank_score.sort_values(ascending=False).index[: 3 * top_k_per_dim]
    py_cols = [c for c in top if corr[c] > 0][:top_k_per_dim]
    qhr_cols = [c for c in top if corr[c] < 0][:top_k_per_dim]
    ry_cols = [c for c in top if c not in py_cols and c not in qhr_cols][:top_k_per_dim]

    return pd.DataFrame(
        {
            "production_yield": z[py_cols].mean(axis=1),
            "quality_hold_rate": -z[qhr_cols].mean(axis=1),
            "rework_yield": z[ry_cols].mean(axis=1),
        }
    )


def calibrate(schema_df: pd.DataFrame, dag: TemporalDAG) -> dict:
    data = {c: schema_df[c].to_numpy() for c in schema_df.columns}
    fitted = fit_calibration(data, dag)
    defaults = default_node_calibration(dag)
    for node, cal in defaults.items():
        fitted.setdefault(node, cal)
    return fitted


def default_calibration(dag: TemporalDAG) -> dict:
    overrides = {
        "production_yield": {"mean": 0.92, "std": 0.04, "ar_coeffs": [0.4, 0.1, 0.0, 0.0]},
        "quality_hold_rate": {"mean": 0.03, "std": 0.015, "ar_coeffs": [0.3, 0.05, 0.0, 0.0]},
        "rework_yield": {"mean": 0.85, "std": 0.05, "ar_coeffs": [0.4, 0.0, 0.0, 0.0]},
        "component_capacity": {"mean": 1000.0, "std": 80.0, "ar_coeffs": [0.5, 0.0, 0.0, 0.0]},
        "component_inventory": {"mean": 500.0, "std": 70.0, "ar_coeffs": [0.6, 0.1, 0.0, 0.0]},
        "supplier_lead_time": {"mean": 30.0, "std": 5.0, "ar_coeffs": [0.5, 0.0, 0.0, 0.0]},
        "production_demand": {"mean": 800.0, "std": 100.0, "ar_coeffs": [0.5, 0.1, 0.0, 0.0]},
        "production_delay": {"mean": 0.5, "std": 0.3, "ar_coeffs": [0.3, 0.0, 0.0, 0.0]},
        "product_priority": {"mean": 0.5, "std": 0.15, "ar_coeffs": [0.7, 0.0, 0.0, 0.0]},
        "customer_allocation_pressure": {"mean": 0.4, "std": 0.1, "ar_coeffs": [0.4, 0.0, 0.0, 0.0]},
    }
    return default_node_calibration(dag, overrides=overrides)
