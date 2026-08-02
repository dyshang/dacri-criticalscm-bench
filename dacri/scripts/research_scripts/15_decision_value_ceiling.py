"""Decision-value ceiling: how close are the rankers to the oracle?

This is the value-of-the-solution check (measuring the scenario-specific value
of the intervention). For each test episode the perfect-foresight oracle selects the
argmax-Y candidate; its normalized loss avoided is the maximum any policy could
achieve on that episode. Comparing the learned ranker and the baselines to this
ceiling shows (a) that severity-only is far from the best possible action rather than merely below
a low ceiling, and (b) how much headroom remains for a better ranker.

Reproduces the §VIII-C / §8.5 "decision-value ceiling" paragraph.

Usage (from the dacri/ package root):
    PYTHONPATH=. python scripts/research_scripts/15_decision_value_ceiling.py            # DI SE CM, seeds 0-2
    PYTHONPATH=. python scripts/research_scripts/15_decision_value_ceiling.py --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import csv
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
from dacri.losses import CMLoss, DILoss, SELoss
from dacri.ranking.harness import build_ranking_dataset

ARCHS = {
    "DI": (build_di, di_cal, DILoss, "configs/disruptions_di.yaml", 30, 120, 0.3),
    "SE": (build_se, se_cal, SELoss, "configs/disruptions_se.yaml", 21, 120, 0.3),
    "CM": (build_cm, cm_cal, CMLoss, "configs/disruptions_cm.yaml", 26, 156, 0.1),
}


def main(archetypes, seeds, n_episodes, out_path):
    print(f"archetypes={archetypes} seeds={seeds} n_episodes={n_episodes}")
    print("(oracle = argmax-Y candidate per episode; normalized by no-action loss)\n")
    rows = []
    summary_rows = []
    for name in archetypes:
        b, cal, loss, yaml_path, h, ns, cost_scale = ARCHS[name]
        dag = b()
        c = cal(dag)
        templates = load_disruption_library(yaml_path)
        vals = []
        for seed in seeds:
            seed_vals = []
            ds = build_ranking_dataset(
                dag=dag, cal=c, templates=templates, loss_class=loss,
                loss_horizon=h, n_episodes=n_episodes, n_steps=ns,
                base_seed=seed * 1000 + 500,  # test split, matching 04_run_ranker.py
                cost_scale=cost_scale,
            )
            for dp in ds:
                if dp.y_labels.size and dp.no_action_loss > 0:
                    seed_vals.append(float(np.max(dp.y_labels)) / dp.no_action_loss)
            vals.extend(seed_vals)
            rows.append({
                "archetype": name,
                "seed": seed,
                "n_episodes": len(seed_vals),
                "oracle_net_mean": float(np.mean(seed_vals)),
            })
        per_seed = np.array([r["oracle_net_mean"] for r in rows if r["archetype"] == name])
        summary_rows.append({
            "archetype": name,
            "seed": "median",
            "n_episodes": sum(r["n_episodes"] for r in rows if r["archetype"] == name),
            "oracle_net_mean": float(np.median(per_seed)),
            "oracle_net_iqr_low": float(np.quantile(per_seed, 0.25)),
            "oracle_net_iqr_high": float(np.quantile(per_seed, 0.75)),
            "oracle_net_pooled_mean": float(np.mean(vals)),
        })
        s = summary_rows[-1]
        print(
            f"{name}: ORACLE median seed mean = {s['oracle_net_mean']:.3f} "
            f"[{s['oracle_net_iqr_low']:.3f}, {s['oracle_net_iqr_high']:.3f}]  "
            f"pooled mean={s['oracle_net_pooled_mean']:.3f} (n={s['n_episodes']} episodes)"
        )

    out = ROOT / out_path
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "archetype", "seed", "n_episodes", "oracle_net_mean",
        "oracle_net_iqr_low", "oracle_net_iqr_high", "oracle_net_pooled_mean",
    ]
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows + summary_rows:
            writer.writerow(row)
    print(f"\n[done] wrote {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archetypes", nargs="+", default=["DI", "SE", "CM"],
                   choices=["DI", "SE", "CM"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--n-episodes", type=int, default=200)
    p.add_argument("--out", default="outputs/tables/table_x_decision_value_ceiling.csv")
    a = p.parse_args()
    main(a.archetypes, a.seeds, a.n_episodes, a.out)
