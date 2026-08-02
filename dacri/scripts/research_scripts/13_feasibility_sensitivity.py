"""Sensitivity audit for the feasibility-weighted Y label.

The main paper uses phi = clip(1 - 0.75 * |z_i|, 0.1, 1), where |z_i| is the
candidate's baseline displacement at detection time. This script recomputes the
loss-optimal-vs-injected-root agreement rate across alternative alpha/floor
settings using the same data path as scripts/04_run_ranker.py.

Usage:
    python scripts/research_scripts/13_feasibility_sensitivity.py --archetypes DI SE CM
    python scripts/research_scripts/13_feasibility_sensitivity.py --n-episodes 50
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dacri.archetypes import build_cm, build_di, build_se
from dacri.calibration import load_disruption_library
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.losses.critical_materials import CMLoss
from dacri.losses.digital_infra import DILoss
from dacri.losses.semiconductors import SELoss
from dacri.ranking.harness import build_ranking_dataset


ARCHS = {
    "DI": {"build": build_di, "cal": di_cal, "loss": DILoss,
           "disruption_yaml": "configs/disruptions_di.yaml", "horizon": 30, "n_steps": 120,
           "cost_scale": 0.3},
    "SE": {"build": build_se, "cal": se_cal, "loss": SELoss,
           "disruption_yaml": "configs/disruptions_se.yaml", "horizon": 21, "n_steps": 120,
           "cost_scale": 0.3},
    "CM": {"build": build_cm, "cal": cm_cal, "loss": CMLoss,
           "disruption_yaml": "configs/disruptions_cm.yaml", "horizon": 26, "n_steps": 156,
           "cost_scale": 0.1},
}

SETTINGS = [
    ("no_attenuation", 0.0, 1.0),
    ("mild_attenuation", 0.375, 0.1),
    ("current", 0.75, 0.1),
    ("higher_floor", 0.75, 0.3),
]


def agreement_rate(dataset) -> tuple[int, int, float]:
    n_agree = 0
    for dp in dataset:
        if dp.y_labels.size == 0:
            continue
        best = dp.candidates[int(np.argmax(dp.y_labels))]
        n_agree += int(best == dp.true_root)
    total = len(dataset)
    return n_agree, total, n_agree / total if total else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archetypes", nargs="+", default=["DI", "SE", "CM"], choices=ARCHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-episodes", type=int, default=200)
    parser.add_argument(
        "--settings",
        nargs="+",
        default=[s[0] for s in SETTINGS],
        choices=[s[0] for s in SETTINGS],
    )
    parser.add_argument("--out", default="outputs/tables/table_x_feasibility_sensitivity.csv")
    args = parser.parse_args()

    selected = [s for s in SETTINGS if s[0] in set(args.settings)]
    rows: list[dict] = []
    for arch_name in args.archetypes:
        cfg = ARCHS[arch_name]
        dag = cfg["build"]()
        cal = cfg["cal"](dag)
        templates = load_disruption_library(cfg["disruption_yaml"])
        for setting, alpha, floor in selected:
            pooled_agree = 0
            pooled_total = 0
            for seed in args.seeds:
                data = build_ranking_dataset(
                    dag=dag,
                    cal=cal,
                    templates=templates,
                    loss_class=cfg["loss"],
                    loss_horizon=cfg["horizon"],
                    n_episodes=args.n_episodes,
                    n_steps=cfg["n_steps"],
                    base_seed=seed * 1000 + 500,
                    cost_scale=cfg["cost_scale"],
                    feasibility_alpha=alpha,
                    feasibility_floor=floor,
                )
                n_agree, n_total, _ = agreement_rate(data)
                pooled_agree += n_agree
                pooled_total += n_total
            agree = pooled_agree / pooled_total if pooled_total else float("nan")
            rows.append({
                "archetype": arch_name,
                "setting": setting,
                "alpha": alpha,
                "floor": floor,
                "agreement": agree,
                "disagreement": 1.0 - agree,
                "n_agree": pooled_agree,
                "n_total": pooled_total,
            })
            print(
                f"{arch_name} {setting} alpha={alpha:g} floor={floor:g} "
                f"agreement={agree:.3f} disagreement={1.0 - agree:.3f}"
            )

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] wrote {out}")


if __name__ == "__main__":
    main()
