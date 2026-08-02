"""Training-size sensitivity for the LambdaMART ranker.

The same held-out test set is reused within each archetype/seed while the
training prefix grows. This addresses whether the main result is visibly
under-trained or unstable at the paper's 200-episode training size.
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
from dacri.ranking import ConstantBufferRanker, TrainSelectedStaticRanker
from dacri.ranking.harness import (
    build_ranking_dataset,
    evaluate_ranker,
    train_lambdamart,
)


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


def _summary(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    return (
        float(np.median(arr)),
        float(np.quantile(arr, 0.25)),
        float(np.quantile(arr, 0.75)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archetypes", nargs="+", default=list(ARCHS), choices=ARCHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--train-sizes", nargs="+", type=int, default=[25, 50, 100, 200])
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--out", default="outputs/tables/table_x_learning_curve.csv")
    args = parser.parse_args()

    rows: list[dict] = []
    for arch in args.archetypes:
        cfg = ARCHS[arch]
        dag = cfg["build"]()
        cal = cfg["cal"](dag)
        templates = load_disruption_library(cfg["yaml"])
        values = {
            size: {"lambdamart": [], "train_selected_static": [], "constant_buffer": []}
            for size in args.train_sizes
        }

        for seed in args.seeds:
            common = dict(
                dag=dag,
                cal=cal,
                templates=templates,
                loss_class=cfg["loss"],
                loss_horizon=cfg["horizon"],
                n_steps=cfg["n_steps"],
                cost_scale=cfg["cost_scale"],
            )
            test = build_ranking_dataset(
                n_episodes=args.n_test,
                base_seed=seed * 1000 + max(args.train_sizes),
                **common,
            )
            cb = ConstantBufferRanker(buffer_node=cfg["buffer"]).fit()
            cb_value = evaluate_ranker(cb, test, arch, "constant_buffer").loss_avoided_mean

            for size in args.train_sizes:
                train = build_ranking_dataset(
                    n_episodes=size,
                    base_seed=seed * 1000,
                    **common,
                )
                rankers = {
                    "lambdamart": train_lambdamart(train, random_state=seed),
                    "train_selected_static": TrainSelectedStaticRanker().fit(train),
                }
                for name, ranker in rankers.items():
                    result = evaluate_ranker(ranker, test, arch, name)
                    values[size][name].append(result.loss_avoided_mean)
                values[size]["constant_buffer"].append(cb_value)
                print(
                    f"{arch} seed={seed} n_train={size} "
                    f"LM={values[size]['lambdamart'][-1]:.4f} "
                    f"static={values[size]['train_selected_static'][-1]:.4f} "
                    f"CB={cb_value:.4f}",
                    flush=True,
                )

        for size in args.train_sizes:
            for method, method_values in values[size].items():
                median, q1, q3 = _summary(method_values)
                rows.append({
                    "archetype": arch,
                    "n_train": size,
                    "n_test": args.n_test,
                    "method": method,
                    "net_median": median,
                    "net_iqr_low": q1,
                    "net_iqr_high": q3,
                })

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
