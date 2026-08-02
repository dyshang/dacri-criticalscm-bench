"""USGS Mineral Commodity Summaries calibration for Critical Materials (§7.3)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from dacri.bench import TemporalDAG
from .base import fit_calibration, default_node_calibration


# Approximate cobalt annual statistics from USGS MCS 2020–2024.
# Replace with parsed-CSV values once mcs2025_cobalt_world.csv is downloaded.
COBALT_ANNUAL_FALLBACK = pd.DataFrame(
    {
        "year": [2020, 2021, 2022, 2023, 2024],
        "world_mine_production_kt": [142, 165, 198, 230, 240],
        "us_apparent_consumption_kt": [10.5, 11.8, 12.5, 12.0, 12.6],
        "us_net_import_reliance_pct": [76, 75, 76, 75, 76],
        "us_stocks_kt": [0.7, 0.7, 0.8, 0.9, 0.9],
        "us_recycling_share_pct": [29, 30, 30, 31, 31],
        "price_usd_per_kg": [33, 51, 64, 35, 28],
    }
)


def load_cobalt_annual(csv_path: str | Path | None = None) -> pd.DataFrame:
    if csv_path is None or not Path(csv_path).exists():
        return COBALT_ANNUAL_FALLBACK.copy()
    return pd.read_csv(csv_path)


def annual_to_weekly(annual: pd.DataFrame) -> pd.DataFrame:
    """Cubic-spline interpolate annual series to weekly resolution preserving period sums."""
    years = annual["year"].to_numpy()
    weekly_index = []
    weekly_rows = []
    for y in years:
        for w in range(52):
            weekly_index.append((y, w))

    for col in annual.columns:
        if col == "year":
            continue
        values = annual[col].to_numpy(dtype=float)
        spline = CubicSpline(years, values, bc_type="natural")
        fine_years = np.array([y + w / 52.0 for (y, w) in weekly_index])
        weekly_rows.append((col, spline(fine_years)))

    out = pd.DataFrame({col: vals for col, vals in weekly_rows})
    out["year"] = [y for (y, _) in weekly_index]
    out["week"] = [w for (_, w) in weekly_index]
    return out


def calibrate(weekly: pd.DataFrame, dag: TemporalDAG) -> dict:
    data = {
        "refined_material_demand": weekly["us_apparent_consumption_kt"].to_numpy() / 52.0,
        "apparent_consumption": weekly["us_apparent_consumption_kt"].to_numpy() / 52.0,
        "stockpile_buffer": weekly["us_stocks_kt"].to_numpy(),
        "net_import_reliance": weekly["us_net_import_reliance_pct"].to_numpy() / 100.0,
        "recycler_recovery_yield": weekly["us_recycling_share_pct"].to_numpy() / 100.0,
    }
    fitted = fit_calibration(data, dag)
    defaults = default_node_calibration(dag)
    for node, cal in defaults.items():
        fitted.setdefault(node, cal)
    return fitted


def default_calibration(dag: TemporalDAG) -> dict:
    overrides = {
        "refined_material_demand": {"mean": 0.24, "std": 0.04, "ar_coeffs": [0.5, 0.1, 0.0, 0.0]},
        "refined_material_availability": {"mean": 1.0, "std": 0.15, "ar_coeffs": [0.6, 0.1, 0.0, 0.0]},
        "stockpile_buffer": {"mean": 0.85, "std": 0.10, "ar_coeffs": [0.7, 0.1, 0.0, 0.0]},
        "recycler_recovery_yield": {"mean": 0.30, "std": 0.03, "ar_coeffs": [0.6, 0.0, 0.0, 0.0]},
        "refining_purity_rate": {"mean": 0.98, "std": 0.01, "ar_coeffs": [0.5, 0.0, 0.0, 0.0]},
        "allocation_shortfall": {"mean": 0.0, "std": 0.05, "ar_coeffs": [0.3, 0.0, 0.0, 0.0]},
        "end_use_criticality": {"mean": 0.5, "std": 0.15, "ar_coeffs": [0.7, 0.0, 0.0, 0.0]},
        "apparent_consumption": {"mean": 0.24, "std": 0.04,
                                  "ar_coeffs": [0.5, 0.0, 0.0, 0.0],
                                  "seasonal_amp": 0.02, "seasonal_phase": 0.0},
        "net_import_reliance": {"mean": 0.76, "std": 0.04, "ar_coeffs": [0.7, 0.0, 0.0, 0.0]},
    }
    return default_node_calibration(dag, overrides=overrides)
