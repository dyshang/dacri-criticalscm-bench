"""Backblaze drive-stats calibration (§7.1)."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from dacri.bench import TemporalDAG
from .base import fit_calibration, default_node_calibration


BACKBLAZE_URL_TEMPLATE = (
    "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_Q{q}_{year}.zip"
)


def fetch(out_dir: str | Path, year: int = 2024, quarter: int = 1) -> Path:
    """Download and extract one Backblaze quarter to out_dir/data_Q{q}_{year}/.

    Streams the multi-hundred-megabyte zip to disk to avoid memory pressure.
    """
    import requests

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_dir = out_dir / f"data_Q{quarter}_{year}"
    if target_dir.exists() and any(target_dir.rglob("*.csv")):
        return target_dir

    url = BACKBLAZE_URL_TEMPLATE.format(q=quarter, year=year)
    zip_path = out_dir / f"data_Q{quarter}_{year}.zip"

    if not zip_path.exists():
        with requests.get(url, stream=True, timeout=600) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            mb_total = total // (1024 * 1024) if total else 0
            downloaded = 0
            last_decile = -1
            with open(zip_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        decile = downloaded * 10 // total
                        if decile != last_decile:
                            mb_now = downloaded // (1024 * 1024)
                            print(f"  backblaze: {decile * 10}% ({mb_now}/{mb_total} MB)", flush=True)
                            last_decile = decile

    print(f"  backblaze: extracting {zip_path.name} ...", flush=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    return target_dir


def aggregate(quarter_dir: str | Path) -> pd.DataFrame:
    """Aggregate per-day fault-rate and repair-demand surrogates per drive family."""
    quarter_dir = Path(quarter_dir)
    csv_files = sorted(quarter_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"no CSVs found in {quarter_dir}")

    rows = []
    for f in csv_files:
        df = pd.read_csv(f, usecols=["date", "model", "capacity_bytes", "failure"], dtype={"failure": int})
        rows.append(df)
    big = pd.concat(rows, ignore_index=True)
    big["date"] = pd.to_datetime(big["date"])

    daily = (
        big.groupby("date")
        .agg(
            n_drives=("model", "count"),
            n_failures=("failure", "sum"),
        )
        .sort_index()
    )
    failures = np.asarray(daily["n_failures"], dtype=float)
    drives = np.asarray(daily["n_drives"], dtype=float)
    daily = daily.assign(
        drive_failure_rate=failures / np.maximum(drives, 1.0),
        repair_demand=failures,
    )
    return daily.reset_index()


def calibrate(daily: pd.DataFrame, dag: TemporalDAG) -> dict:
    """Map aggregated Backblaze stats to NodeCalibration for DI nodes."""
    data = {
        "drive_failure_rate": daily["drive_failure_rate"].to_numpy(),
        "repair_demand": daily["repair_demand"].to_numpy(),
    }
    fitted = fit_calibration(data, dag)
    # other DI nodes: fall back to defaults; per-node overrides can be added once
    # internal datasets are available
    defaults = default_node_calibration(dag)
    for node, cal in defaults.items():
        fitted.setdefault(node, cal)
    return fitted


def default_calibration(dag: TemporalDAG) -> dict:
    """Calibration to use before real Backblaze data is loaded."""
    overrides = {
        "drive_failure_rate": {"mean": 0.0012, "std": 0.0005, "ar_coeffs": [0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.1]},
        "repair_demand": {"mean": 25.0, "std": 7.0, "ar_coeffs": [0.6, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]},
        "spare_availability": {"mean": 100.0, "std": 15.0, "ar_coeffs": [0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
        "spare_buffer_level": {"mean": 80.0, "std": 12.0, "ar_coeffs": [0.6, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]},
        "recycler_recovery_yield": {"mean": 0.70, "std": 0.05, "ar_coeffs": [0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]},
        "rework_throughput": {"mean": 30.0, "std": 6.0, "ar_coeffs": [0.4, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]},
        "supplier_lead_time": {"mean": 21.0, "std": 4.0, "ar_coeffs": [0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]},
        "quality_hold_rate": {"mean": 0.02, "std": 0.005, "ar_coeffs": [0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
        "downtime_risk": {"mean": 0.10, "std": 0.04, "ar_coeffs": [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
        "asset_priority": {"mean": 0.5, "std": 0.15, "ar_coeffs": [0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
        "fleet_utilization": {"mean": 0.65, "std": 0.08, "ar_coeffs": [0.4, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
                              "seasonal_amp": 0.05, "seasonal_phase": 0.0},
        "reverse_logistics_inflow": {"mean": 18.0, "std": 4.0, "ar_coeffs": [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
    }
    return default_node_calibration(dag, overrides=overrides)
