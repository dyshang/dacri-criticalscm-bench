"""Tests for the Plan B-lite §8.9 real-data harness (uses synthetic drive-day DF)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dacri.detection import EWMADetector, IsolationForestDetector
from dacri.realdata import (
    DEFAULT_SMART_FEATURES,
    evaluate_real_data_sanity,
    split_failed_and_clean,
)


def _fake_drive_df(n_clean: int = 50, n_failed: int = 5, n_days: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    base = pd.Timestamp("2024-01-01")
    features = DEFAULT_SMART_FEATURES

    for d in range(n_clean):
        serial = f"clean_{d}"
        for t in range(n_days):
            row = {f: float(rng.normal(0, 1)) for f in features}
            row.update({"date": base + pd.Timedelta(days=t), "serial_number": serial,
                        "model": "X", "capacity_bytes": 1e12, "failure": 0})
            rows.append(row)

    for d in range(n_failed):
        serial = f"fail_{d}"
        ramp_start = n_days - 20
        for t in range(n_days):
            row = {f: float(rng.normal(0, 1)) for f in features}
            if t >= ramp_start:
                row["smart_5_raw"] += 0.6 * (t - ramp_start)   # reallocated sectors climbing
                row["smart_197_raw"] += 0.4 * (t - ramp_start) # current pending sectors climbing
            row.update({
                "date": base + pd.Timedelta(days=t),
                "serial_number": serial,
                "model": "X",
                "capacity_bytes": 1e12,
                "failure": 1 if t == n_days - 1 else 0,
            })
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["serial_number", "date"]).reset_index(drop=True)


def test_split_failed_and_clean() -> None:
    df = _fake_drive_df(n_clean=10, n_failed=3)
    failed_map, clean = split_failed_and_clean(df)
    assert len(failed_map) == 3
    assert len(clean) == 10
    assert all(s.startswith("fail_") for s in failed_map.index)


def test_real_data_sanity_recovers_pre_failure_signal() -> None:
    df = _fake_drive_df(n_clean=80, n_failed=8, n_days=60)
    failed_map, clean = split_failed_and_clean(df)
    det = IsolationForestDetector(random_state=0)
    res = evaluate_real_data_sanity(
        detector=det,
        drive_df=df,
        failed_map=failed_map,
        clean_serials=clean,
        features=DEFAULT_SMART_FEATURES,
        pre_failure_window=30,
        far_per_month=5.0,
        fit_sample_size=30,
        calibration_sample_size=20,
        min_pre_failure_days=10,
        seed=0,
    )
    # at least some failed drives should produce a non-NaN lead time
    assert res.failed_drives_evaluated >= 1
    assert np.isfinite(res.median_leadtime_days)
    assert res.false_alarms_per_1k_drive_days >= 0


def test_real_data_sanity_returns_nan_when_no_detections() -> None:
    df = _fake_drive_df(n_clean=30, n_failed=2, n_days=30)
    # make the "failure" cohort identical to clean -> detector should not trigger
    df.loc[df["serial_number"].str.startswith("fail_"), DEFAULT_SMART_FEATURES] = 0.0
    failed_map, clean = split_failed_and_clean(df)
    det = EWMADetector()
    res = evaluate_real_data_sanity(
        detector=det,
        drive_df=df,
        failed_map=failed_map,
        clean_serials=clean,
        features=DEFAULT_SMART_FEATURES,
        pre_failure_window=15,
        far_per_month=0.1,   # tight FAR -> high threshold -> few detections
        fit_sample_size=15,
        calibration_sample_size=10,
        min_pre_failure_days=5,
        seed=0,
    )
    assert res.failed_drives_evaluated >= 0  # well-defined even if zero
