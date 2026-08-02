"""Partial and delayed intervention sensitivity for the hard-clamp assumption.

This script directly recomputes Y labels under less idealized counterfactual
interventions. It reports normalized net value for LambdaMART, constant-buffer,
    and severity-only, plus LambdaMART value retention relative to an immediate
    detection-time hard clamp.

Usage:
    PYTHONPATH=. python scripts/research_scripts/16_intervention_sensitivity.py
    PYTHONPATH=. python scripts/research_scripts/16_intervention_sensitivity.py --n-train 50 --n-test 50 --seeds 0
"""
from __future__ import annotations

import argparse
import csv
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRanker was fitted with feature names",
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dacri.archetypes import build_cm, build_di, build_se
from dacri.calibration import load_disruption_library
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.losses import CMLoss, DILoss, SELoss
from dacri.ranking import ConstantBufferRanker, SeverityOnlyRanker
from dacri.ranking.harness import build_ranking_dataset, evaluate_ranker, train_lambdamart


ARCHS = {
    "DI": {"build": build_di, "cal": di_cal, "loss": DILoss,
           "yaml": "configs/disruptions_di.yaml", "horizon": 30, "n_steps": 120,
           "cost_scale": 0.3, "buffer": "spare_buffer_level"},
    "SE": {"build": build_se, "cal": se_cal, "loss": SELoss,
           "yaml": "configs/disruptions_se.yaml", "horizon": 21, "n_steps": 120,
           "cost_scale": 0.3, "buffer": "component_inventory"},
    "CM": {"build": build_cm, "cal": cm_cal, "loss": CMLoss,
           "yaml": "configs/disruptions_cm.yaml", "horizon": 26, "n_steps": 156,
           "cost_scale": 0.1, "buffer": "stockpile_buffer"},
}

SCENARIOS = [
    ("full_hard_clamp", 1.0, 0),
    ("partial_75", 0.75, 0),
    ("partial_50", 0.50, 0),
    # Delayed scenarios start at detection time plus the listed lag.
    ("delayed_5", 1.0, 5),
    ("partial_75_delayed_5", 0.75, 5),
]


def _q(values: list[float], p: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), p))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archetypes", nargs="+", default=["DI", "SE", "CM"], choices=ARCHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--n-train", type=int, default=100)
    parser.add_argument("--n-test", type=int, default=100)
    parser.add_argument("--out", default="outputs/tables/table_x_intervention_sensitivity.csv")
    args = parser.parse_args()

    rows: list[dict] = []
    full_lm: dict[str, float] = {}

    for arch in args.archetypes:
        cfg = ARCHS[arch]
        dag = cfg["build"]()
        cal = cfg["cal"](dag)
        templates = load_disruption_library(cfg["yaml"])
        print(
            f"\n=== {arch} train={args.n_train} test={args.n_test} seeds={args.seeds} ===",
            flush=True,
        )

        for scenario, strength, delay in SCENARIOS:
            method_values = {"lambdamart": [], "constant_buffer": [], "severity_only": []}
            for seed in args.seeds:
                common = dict(
                    dag=dag,
                    cal=cal,
                    templates=templates,
                    loss_class=cfg["loss"],
                    loss_horizon=cfg["horizon"],
                    n_steps=cfg["n_steps"],
                    cost_scale=cfg["cost_scale"],
                    intervention_strength=strength,
                    intervention_delay=delay,
                )
                train = build_ranking_dataset(
                    n_episodes=args.n_train,
                    base_seed=seed * 1000,
                    **common,
                )
                test = build_ranking_dataset(
                    n_episodes=args.n_test,
                    base_seed=seed * 1000 + args.n_train,
                    **common,
                )
                rankers = {
                    "lambdamart": train_lambdamart(train, random_state=seed),
                    "constant_buffer": ConstantBufferRanker(
                        buffer_node=cfg["buffer"]
                    ).fit(),
                    "severity_only": SeverityOnlyRanker().fit(),
                }
                for method, ranker in rankers.items():
                    res = evaluate_ranker(ranker, test, arch, method)
                    method_values[method].append(res.loss_avoided_mean)

            lm_median = float(np.median(method_values["lambdamart"]))
            if scenario == "full_hard_clamp":
                full_lm[arch] = lm_median
            retention = lm_median / full_lm[arch] if full_lm.get(arch) else float("nan")
            row = {
                "archetype": arch,
                "scenario": scenario,
                "intervention_strength": strength,
                "delay_after_detection": delay,
                "lambdamart_net_median": lm_median,
                "lambdamart_net_iqr_low": _q(method_values["lambdamart"], 0.25),
                "lambdamart_net_iqr_high": _q(method_values["lambdamart"], 0.75),
                "constant_buffer_net_median": float(np.median(method_values["constant_buffer"])),
                "severity_only_net_median": float(np.median(method_values["severity_only"])),
                "lambdamart_value_retention": retention,
            }
            rows.append(row)
            print(
                f"{scenario:22s} LM={row['lambdamart_net_median']:.4f} "
                f"CB={row['constant_buffer_net_median']:.4f} "
                f"severity={row['severity_only_net_median']:.4f} "
                f"retention={row['lambdamart_value_retention']:.0%}",
                flush=True,
            )

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[done] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
