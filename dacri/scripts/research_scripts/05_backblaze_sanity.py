"""Run the §8.9 Plan B-lite real-data detection sanity check on Backblaze.

Saves all outputs to outputs/:
    outputs/logs/backblaze_sanity_<stamp>.log              full stdout
    outputs/tables/table_ix_backblaze.csv                  Table IX rows
    outputs/raw/backblaze_leadtimes_<method>.json          per-drive lead times
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

from dacri.detection import available_detectors
from dacri.realdata import (
    DEFAULT_SMART_FEATURES,
    build_drive_index,
    evaluate_real_data_sanity,
    load_drive_level,
    split_failed_and_clean,
)


class _Tee:
    """Mirror stdout to a logfile so the run is reproducible from disk."""

    def __init__(self, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(log_path, "w")
        self._stdout = sys.stdout
        sys.stdout = self

    def write(self, s: str) -> None:
        self._stdout.write(s)
        self._stdout.flush()
        self._log.write(s)
        self._log.flush()

    def flush(self) -> None:
        self._stdout.flush()
        self._log.flush()

    def close(self) -> None:
        sys.stdout = self._stdout
        self._log.close()


def main(
    quarter_dir: str,
    methods: list[str],
    far: float,
    pre_window: int,
    fit_size: int,
    calibration_size: int,
    max_failed: int | None,
    seed: int,
    out_dir: str,
) -> None:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(out_dir)
    tee = _Tee(out_root / "logs" / f"backblaze_sanity_{stamp}.log")
    table_path = out_root / "tables" / "table_ix_backblaze.csv"
    raw_dir = out_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    table_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        print(f"run timestamp: {stamp}")
        print(f"quarter: {quarter_dir}")
        print(f"methods: {methods}")
        print(f"FAR budget: {far}/month, pre-failure window: {pre_window} days")
        print()

        print(f"[load] reading CSVs from {quarter_dir}", flush=True)
        df = load_drive_level(quarter_dir, show_progress=True)
        print(f"[load] drive-days: {len(df):,}  unique drives: {df['serial_number'].nunique():,}")

        failed_map, clean = split_failed_and_clean(df)
        print(f"[load] failed drives: {len(failed_map)}  clean drives: {len(clean):,}")

        print("[index] grouping by serial ...", flush=True)
        drive_index = build_drive_index(df, DEFAULT_SMART_FEATURES)
        print(f"[index] {len(drive_index):,} drive traces materialized")

        detectors_avail = available_detectors(include_torch=True)
        rows = []
        for m in methods:
            if m not in detectors_avail:
                print(f"\nskipping {m} (not available)")
                continue
            print(f"\n[evaluate] {m}", flush=True)
            cls = detectors_avail[m]
            if m == "ewma_mad":
                det = cls()
            elif m == "isolation_forest":
                det = cls(random_state=seed)
            else:
                det = cls(window=14, epochs=10, seed=seed)
            res = evaluate_real_data_sanity(
                detector=det,
                drive_df=df,
                failed_map=failed_map,
                clean_serials=clean,
                features=DEFAULT_SMART_FEATURES,
                pre_failure_window=pre_window,
                far_per_month=far,
                fit_sample_size=fit_size,
                calibration_sample_size=calibration_size,
                max_failed=max_failed,
                seed=seed,
                verbose=True,
                drive_index=drive_index,
            )
            print(f"  failed drives evaluated: {res.failed_drives_evaluated}")
            print(
                f"  median lead time: {res.median_leadtime_days:.2f} days  "
                f"IQR [{res.leadtime_iqr_low:.2f}, {res.leadtime_iqr_high:.2f}]"
            )
            print(f"  false alarms / 1 000 drive-days: {res.false_alarms_per_1k_drive_days:.3f}")

            raw_path = raw_dir / f"backblaze_leadtimes_{m}_{stamp}.json"
            raw_path.write_text(
                json.dumps(
                    {
                        "method": res.method,
                        "leadtimes_days": res.raw_leadtimes,
                        "serials": res.raw_serials,
                        "config": {
                            "far_per_month": far,
                            "pre_failure_window": pre_window,
                            "fit_sample_size": fit_size,
                            "calibration_sample_size": calibration_size,
                            "max_failed": max_failed,
                            "seed": seed,
                            "quarter_dir": quarter_dir,
                        },
                    },
                    indent=2,
                )
            )
            print(f"  raw lead times -> {raw_path}")

            rows.append({
                "method": res.method,
                "failed_drives_evaluated": res.failed_drives_evaluated,
                "far_target_per_month": res.far_target_per_month,
                "median_leadtime_days": res.median_leadtime_days,
                "iqr_low_days": res.leadtime_iqr_low,
                "iqr_high_days": res.leadtime_iqr_high,
                "false_alarms_per_1k_drive_days": res.false_alarms_per_1k_drive_days,
            })

        if rows:
            pd.DataFrame(rows).to_csv(table_path, index=False)
            print(f"\n[done] Table IX -> {table_path}")
    finally:
        tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quarter-dir", default="data/raw/backblaze/data_Q1_2024")
    parser.add_argument("--methods", nargs="+", default=["ewma_mad", "isolation_forest"])
    parser.add_argument("--far", type=float, default=1.0)
    parser.add_argument("--pre-window", type=int, default=30)
    parser.add_argument("--fit-size", type=int, default=400)
    parser.add_argument("--calibration-size", type=int, default=200)
    parser.add_argument("--max-failed", type=int, default=None,
                        help="cap on failed drives evaluated (None = all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()
    main(
        quarter_dir=args.quarter_dir,
        methods=args.methods,
        far=args.far,
        pre_window=args.pre_window,
        fit_size=args.fit_size,
        calibration_size=args.calibration_size,
        max_failed=args.max_failed,
        seed=args.seed,
        out_dir=args.out_dir,
    )
