"""Bench-side detector evaluation: fills Table I (§8.2) and Table II (§8.3).

Saves to outputs/:
    outputs/logs/run_detectors_<stamp>.log
    outputs/tables/table_i_leadtime.csv
    outputs/tables/table_ii_detection_quality.csv
    outputs/raw/bench_<archetype>_<method>_<seed>.json   per-episode delays
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

from dacri.archetypes import build_di, build_se, build_cm
from dacri.calibration import load_disruption_library
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.detection import available_detectors
from dacri.eval import evaluate_detector_on_archetype


ARCHETYPES = {
    "DI": {
        "build": build_di,
        "cal": di_cal,
        "disruption_yaml": "configs/disruptions_di.yaml",
        "steps_per_month": 30,
        "detection_tolerance": 14,    # ~ max propagation lag in DI
    },
    "SE": {
        "build": build_se,
        "cal": se_cal,
        "disruption_yaml": "configs/disruptions_se.yaml",
        "steps_per_month": 30,
        "detection_tolerance": 10,
    },
    "CM": {
        "build": build_cm,
        "cal": cm_cal,
        "disruption_yaml": "configs/disruptions_cm.yaml",
        "steps_per_month": 4,         # weekly resolution -> ~4 weeks/month
        "detection_tolerance": 6,
    },
}


class _Tee:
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
    archetypes: list[str],
    detectors: list[str],
    n_episodes: int,
    n_clean_steps: int,
    n_episode_steps: int,
    far: float,
    seeds: list[int],
    out_dir: str,
) -> None:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(out_dir)
    tee = _Tee(out_root / "logs" / f"run_detectors_{stamp}.log")

    try:
        print(f"run timestamp: {stamp}")
        print(f"archetypes: {archetypes}")
        print(f"detectors: {detectors}")
        print(f"episodes/archetype: {n_episodes}  seeds: {seeds}")
        print(f"FAR budget: {far}/month\n")

        detectors_avail = available_detectors(include_torch=True)
        rows_table_i, rows_table_ii = [], []

        for arch_name in archetypes:
            cfg = ARCHETYPES[arch_name]
            dag = cfg["build"]()
            cal = cfg["cal"](dag)
            templates = load_disruption_library(cfg["disruption_yaml"])
            print(f"=== {arch_name}  nodes={len(dag.nodes)}  edges={len(dag.edges)}  "
                  f"ar={dag.ar_order}  unit={dag.time_unit} ===")

            for det_name in detectors:
                if det_name not in detectors_avail:
                    print(f"  skip {det_name}: not available")
                    continue
                cls = detectors_avail[det_name]
                for seed in seeds:
                    print(f"\n[{arch_name}] {det_name}  seed={seed}", flush=True)
                    if det_name == "ewma_mad":
                        det = cls()
                    elif det_name == "isolation_forest":
                        det = cls(random_state=seed)
                    else:
                        det = cls(window=14, epochs=10, seed=seed)
                    res = evaluate_detector_on_archetype(
                        detector=det,
                        dag=dag,
                        calibrations=cal,
                        templates=templates,
                        n_episodes=n_episodes,
                        n_clean_steps=n_clean_steps,
                        n_episode_steps=n_episode_steps,
                        far_per_month=far,
                        steps_per_month=cfg["steps_per_month"],
                        base_seed=seed * 1000 + 500,
                        detection_tolerance=cfg["detection_tolerance"],
                    )
                    print(f"  conditional median Δt: {res.median_detection_delay:.2f}  "
                          f"IQR [{res.delay_iqr_low:.2f}, {res.delay_iqr_high:.2f}]   "
                          f"detection rate: {res.detection_rate:.2%}")
                    print(f"  censored median Δt:   {res.censored_median_delay:.2f}  "
                          f"IQR [{res.censored_iqr_low:.2f}, {res.censored_iqr_high:.2f}]   "
                          f"(undetected → {n_episode_steps})")
                    print(f"  F1: {res.event_f1:.3f}  AUPRC: {res.auprc:.3f}   "
                          f"threshold @ FAR≤{far}/month: {res.threshold:.4f}")

                    raw_path = out_root / "raw" / f"bench_{arch_name}_{det_name}_seed{seed}_{stamp}.json"
                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    raw_path.write_text(json.dumps({
                        "archetype": res.archetype,
                        "method": res.method,
                        "seed": res.seed,
                        "delays": res.raw_delays,
                        "injection_times": res.raw_injection_times,
                        "detection_times": res.raw_detection_times,
                        "threshold": res.threshold,
                    }))

                    rows_table_i.append({
                        "archetype": res.archetype,
                        "method": res.method,
                        "seed": res.seed,
                        "n_episodes": res.n_episodes,
                        "far_per_month": res.far_target_per_month,
                        "conditional_median_delay": res.median_detection_delay,
                        "conditional_iqr_low": res.delay_iqr_low,
                        "conditional_iqr_high": res.delay_iqr_high,
                        "detection_rate": res.detection_rate,
                        "censored_median_delay": res.censored_median_delay,
                        "censored_iqr_low": res.censored_iqr_low,
                        "censored_iqr_high": res.censored_iqr_high,
                    })
                    rows_table_ii.append({
                        "archetype": res.archetype,
                        "method": res.method,
                        "seed": res.seed,
                        "n_episodes": res.n_episodes,
                        "precision": res.event_precision,
                        "recall": res.event_recall,
                        "f1": res.event_f1,
                        "auprc": res.auprc,
                    })

        if rows_table_i:
            ti = out_root / "tables" / "table_i_leadtime.csv"
            ti.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows_table_i).to_csv(ti, index=False)
            print(f"\n[done] Table I -> {ti}")
        if rows_table_ii:
            tii = out_root / "tables" / "table_ii_detection_quality.csv"
            pd.DataFrame(rows_table_ii).to_csv(tii, index=False)
            print(f"[done] Table II -> {tii}")
    finally:
        tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archetypes", nargs="+", default=["DI", "SE", "CM"])
    parser.add_argument(
        "--detectors", nargs="+",
        default=["ewma_mad", "isolation_forest", "lstm_ae", "usad", "mtad_gat"],
    )
    parser.add_argument("--n-episodes", type=int, default=30)
    parser.add_argument("--n-clean-steps", type=int, default=365)
    parser.add_argument("--n-episode-steps", type=int, default=120)
    parser.add_argument("--far", type=float, default=1.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()
    main(
        archetypes=args.archetypes,
        detectors=args.detectors,
        n_episodes=args.n_episodes,
        n_clean_steps=args.n_clean_steps,
        n_episode_steps=args.n_episode_steps,
        far=args.far,
        seeds=args.seeds,
        out_dir=args.out_dir,
    )
