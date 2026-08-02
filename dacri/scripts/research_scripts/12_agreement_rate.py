"""Measure how often the loss-optimal intervention differs from the injected root.

For each episode the loss-optimal intervention is argmax_i Y_{i,e}, where Y is the
feasibility-weighted counterfactual loss avoided (§5.4). This script checks how often
that intervention coincides with the injected root cause, reporting the agreement rate
(and its complement) per seed and pooled. A low agreement rate is the quantitative
basis for the paper's claim that *choosing the right intervention is not the same
problem as naming the injected root cause* — severity- or root-oriented triage targets
the literal anomaly, while the loss-optimal action is typically a downstream
lifecycle/inventory mediator.

It reuses the EXACT `build_ranking_dataset` path the ranker experiments use
(04_run_ranker.py), so the candidate sets and Y labels are identical to Table V.

Usage (from the dacri/ package root, with numpy installed):

    python scripts/research_scripts/12_agreement_rate.py                       # DI, seeds 0-4, 200 test episodes
    python scripts/research_scripts/12_agreement_rate.py --archetypes DI SE CM # all three
    python scripts/research_scripts/12_agreement_rate.py --seeds 0 --n-episodes 200

This script is the source of record for the agreement figure quoted in the paper:
run it and quote the measured value — do not hand-edit the number.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dacri.archetypes import build_di, build_se, build_cm
from dacri.calibration import load_disruption_library
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.losses.digital_infra import DILoss
from dacri.losses.semiconductors import SELoss
from dacri.losses.critical_materials import CMLoss
from dacri.ranking.harness import build_ranking_dataset

# Mirror the exact configuration block in 04_run_ranker.py.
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


def agreement_for_dataset(dataset) -> tuple[int, int]:
    """Return (n_agree, n_total): episodes where argmax-Y candidate == injected root."""
    n_agree = 0
    for dp in dataset:
        if dp.y_labels.size == 0:
            continue
        argmax_candidate = dp.candidates[int(np.argmax(dp.y_labels))]
        if argmax_candidate == dp.true_root:
            n_agree += 1
    return n_agree, len(dataset)


def main(archetypes: list[str], seeds: list[int], n_episodes: int) -> None:
    print(f"archetypes={archetypes}  seeds={seeds}  n_episodes={n_episodes}")
    print("(test split uses base_seed = seed * 1000 + 500, matching 04_run_ranker.py)\n")

    for arch_name in archetypes:
        cfg = ARCHS[arch_name]
        dag = cfg["build"]()
        cal = cfg["cal"](dag)
        templates = load_disruption_library(cfg["disruption_yaml"])

        pooled_agree, pooled_total = 0, 0
        print(f"=== {arch_name} ===")
        for seed in seeds:
            dataset = build_ranking_dataset(
                dag=dag,
                cal=cal,
                templates=templates,
                loss_class=cfg["loss"],
                loss_horizon=cfg["horizon"],
                n_episodes=n_episodes,
                n_steps=cfg["n_steps"],
                base_seed=seed * 1000 + 500,  # test split, as in 04_run_ranker.py
                cost_scale=cfg["cost_scale"],
            )
            n_agree, n_total = agreement_for_dataset(dataset)
            pooled_agree += n_agree
            pooled_total += n_total
            agree = n_agree / n_total if n_total else float("nan")
            print(f"  seed {seed}: agreement {n_agree}/{n_total} = {agree:.3f}"
                  f"   disagreement = {1 - agree:.3f}")
        agree = pooled_agree / pooled_total if pooled_total else float("nan")
        print(f"  POOLED: agreement {pooled_agree}/{pooled_total} = {agree:.3f}"
              f"   disagreement = {1 - agree:.3f}")
        print(f"  -> {1 - agree:.0%} of episodes: loss-optimal intervention != injected root.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archetypes", nargs="+", default=["DI"], choices=["DI", "SE", "CM"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-episodes", type=int, default=200)
    args = parser.parse_args()
    main(args.archetypes, args.seeds, args.n_episodes)
