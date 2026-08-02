"""Per-drive lead-time evaluator for §8.9."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from dacri.detection.base import AnomalyDetector
from dacri.eval import (
    calibrate_threshold,
    count_threshold_crossings,
    first_crossing,
)


@dataclass
class DriveSanityResult:
    method: str
    failed_drives_evaluated: int
    far_target_per_month: float
    median_leadtime_days: float
    leadtime_iqr_low: float
    leadtime_iqr_high: float
    false_alarms_per_1k_drive_days: float
    raw_leadtimes: list[float] = field(default_factory=list)
    raw_serials: list[str] = field(default_factory=list)


def _impute(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    df = pd.DataFrame(arr)
    return df.ffill().bfill().fillna(0.0).values.astype(float)


def build_drive_index(df: pd.DataFrame, features: list[str]) -> dict[str, np.ndarray]:
    """Pre-group: serial -> imputed [T, len(features)] array, sorted by date."""
    cols_needed = ["serial_number", "date"] + features
    df = df.loc[:, cols_needed].sort_values(by=["serial_number", "date"])
    out: dict[str, np.ndarray] = {}
    for serial, grp in df.groupby("serial_number", sort=False):
        out[str(serial)] = _impute(grp.loc[:, features].to_numpy(dtype=float))
    return out


def evaluate_real_data_sanity(
    detector: AnomalyDetector,
    drive_df: pd.DataFrame,
    failed_map: pd.Series,
    clean_serials: list[str],
    features: list[str],
    pre_failure_window: int = 30,
    far_per_month: float = 1.0,
    fit_sample_size: int = 400,
    calibration_sample_size: int = 200,
    max_failed: int | None = None,
    min_pre_failure_days: int = 7,
    seed: int = 0,
    verbose: bool = False,
    drive_index: dict[str, np.ndarray] | None = None,
) -> DriveSanityResult:
    """Fit detector on a clean cohort, calibrate threshold on a held-out clean cohort,
    and report median lead time + IQR before observed drive failures."""
    if drive_index is None:
        if verbose:
            print("  building drive index ...", flush=True)
        drive_index = build_drive_index(drive_df, features)

    rng = np.random.default_rng(seed)
    clean_arr = np.array(clean_serials)
    rng.shuffle(clean_arr)
    fit_serials = clean_arr[:fit_sample_size].tolist()
    cal_serials = clean_arr[fit_sample_size : fit_sample_size + calibration_sample_size].tolist()

    fit_traces: list[np.ndarray] = []
    for s in fit_serials:
        tr = drive_index.get(s)
        if tr is not None and len(tr) >= min_pre_failure_days:
            fit_traces.append(tr)
    if not fit_traces:
        raise RuntimeError("no clean drives with enough history for fit")
    fit_x = np.concatenate(fit_traces, axis=0)
    if verbose:
        print(f"  fitting {detector.name} on {fit_x.shape[0]:,} drive-days ...", flush=True)
    detector.fit(fit_x)

    cal_scores: list[np.ndarray] = []
    total_cal_days = 0
    for s in cal_serials:
        tr = drive_index.get(s)
        if tr is None or len(tr) < min_pre_failure_days:
            continue
        scores = detector.score(tr)
        cal_scores.append(scores)
        total_cal_days += len(scores)
    if not cal_scores:
        raise RuntimeError("no clean drives for threshold calibration")
    cal_all = np.concatenate(cal_scores)
    threshold = calibrate_threshold(cal_all, far_per_month, steps_per_month=30)
    if verbose:
        print(f"  threshold @ FAR≤{far_per_month}/month = {threshold:.4f}", flush=True)

    total_crossings = sum(count_threshold_crossings(s, threshold) for s in cal_scores)
    far_per_1k = 1000.0 * total_crossings / max(total_cal_days, 1)

    failed_items = list(failed_map.items())
    if max_failed is not None and max_failed < len(failed_items):
        rng.shuffle(failed_items)
        failed_items = failed_items[:max_failed]

    if verbose:
        print(f"  evaluating lead time on {len(failed_items)} failed drives ...", flush=True)

    leadtimes: list[float] = []
    eval_serials: list[str] = []
    for serial, _fail_date in failed_items:
        serial_key = str(serial)
        tr = drive_index.get(serial_key)
        if tr is None or len(tr) < min_pre_failure_days:
            continue
        pre = tr[-pre_failure_window:]
        scores = detector.score(pre)
        det_t = first_crossing(scores, threshold)
        if det_t is None:
            continue
        last_idx = len(pre) - 1
        leadtimes.append(float(last_idx - det_t))
        eval_serials.append(serial_key)

    if leadtimes:
        median = float(np.median(leadtimes))
        lo = float(np.quantile(leadtimes, 0.25))
        hi = float(np.quantile(leadtimes, 0.75))
    else:
        median = lo = hi = float("nan")

    return DriveSanityResult(
        method=detector.name,
        failed_drives_evaluated=len(leadtimes),
        far_target_per_month=far_per_month,
        median_leadtime_days=median,
        leadtime_iqr_low=lo,
        leadtime_iqr_high=hi,
        false_alarms_per_1k_drive_days=far_per_1k,
        raw_leadtimes=leadtimes,
        raw_serials=eval_serials,
    )
