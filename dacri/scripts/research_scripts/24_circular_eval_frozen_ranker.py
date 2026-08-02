"""Circular-evaluation stress test: frozen vs scenario-matched ranker.

Reviewers raised circular evaluation: the ranker is trained on Y labels
computed by the same counterfactual machinery used to score it, so a good NDCG
could reflect the ranker memorizing simulator-specific label artifacts rather
than learning transferable intervention value.

`16_intervention_sensitivity.py` retrains the ranker under each intervention
idealization, so its train and test labels always match. That measures whether
the *conclusion* survives different idealizations; it does not test
circularity, because the ranker never faces a label model it was not trained
on.

This script isolates that. For each archetype:

  - train LambdaMART once on full hard-clamp labels (strength 1.0, delay 0),
    then freeze it;
  - build test sets under five intervention idealizations (full, 75%, 50%,
    delayed, partial+delayed), each with its own realized Y labels;
  - score the frozen ranker on every test set, and compare it against a
    scenario-matched ranker retrained on that idealization.

If the frozen full-clamp ranker retains most of the scenario-matched net
value under mismatched idealizations, its ranking is not exploiting the exact
counterfactual it trained on: the same ordering keeps recovering value when
the intervention model changes. A large frozen-vs-matched gap would be the
signature of circular, label-specific fitting.

A perfect-value oracle (ranking by each test set's own realized labels) gives
the achievable ceiling per scenario.

Usage:
    PYTHONPATH=. python scripts/research_scripts/24_circular_eval_frozen_ranker.py
    PYTHONPATH=. python scripts/research_scripts/24_circular_eval_frozen_ranker.py \
        --n-train 50 --n-test 50 --seeds 0
"""
from __future__ import annotations

import argparse
import csv
import json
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
from dacri.ranking.harness import build_ranking_dataset, evaluate_ranker, train_lambdamart


ARCHS = {
    "DI": {"build": build_di, "cal": di_cal, "loss": DILoss,
           "yaml": "configs/disruptions_di.yaml", "horizon": 30, "n_steps": 120,
           "cost_scale": 0.3},
    "SE": {"build": build_se, "cal": se_cal, "loss": SELoss,
           "yaml": "configs/disruptions_se.yaml", "horizon": 21, "n_steps": 120,
           "cost_scale": 0.3},
    "CM": {"build": build_cm, "cal": cm_cal, "loss": CMLoss,
           "yaml": "configs/disruptions_cm.yaml", "horizon": 26, "n_steps": 156,
           "cost_scale": 0.1},
}

# Same idealizations as 16, so the two tables line up.
SCENARIOS = [
    ("full_hard_clamp", 1.0, 0),
    ("partial_75", 0.75, 0),
    ("partial_50", 0.50, 0),
    ("delayed_5", 1.0, 5),
    ("partial_75_delayed_5", 0.75, 5),
]
TRAIN_SCENARIO = ("full_hard_clamp", 1.0, 0)


class _PerfectValueOracle:
    """Rank each episode by its own realized labels: the achievable ceiling."""

    name = "perfect_value_oracle"

    def rank_episode(self, dp) -> list[str]:
        order = np.argsort(-np.asarray(dp.y_labels, dtype=float))
        return [dp.candidates[i] for i in order]


def _median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=float)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archetypes", nargs="+", default=["DI", "SE", "CM"], choices=ARCHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--n-train", type=int, default=100)
    parser.add_argument("--n-test", type=int, default=100)
    parser.add_argument(
        "--out", default="outputs/tables/table_x_circular_eval_frozen.csv"
    )
    parser.add_argument(
        "--summary-out",
        default="outputs/tables/table_x_circular_eval_summary.json",
    )
    args = parser.parse_args()

    rows: list[dict] = []

    for arch in args.archetypes:
        cfg = ARCHS[arch]
        dag = cfg["build"]()
        cal = cfg["cal"](dag)
        templates = load_disruption_library(cfg["yaml"])
        print(
            f"\n=== {arch} train={args.n_train} test={args.n_test} "
            f"seeds={args.seeds} ===",
            flush=True,
        )

        def common(strength: float, delay: int) -> dict:
            return dict(
                dag=dag, cal=cal, templates=templates,
                loss_class=cfg["loss"], loss_horizon=cfg["horizon"],
                n_steps=cfg["n_steps"], cost_scale=cfg["cost_scale"],
                intervention_strength=strength, intervention_delay=delay,
            )

        # Per-seed collections keyed by scenario.
        frozen_net = {s[0]: [] for s in SCENARIOS}
        matched_net = {s[0]: [] for s in SCENARIOS}
        oracle_net = {s[0]: [] for s in SCENARIOS}

        for seed in args.seeds:
            # Train the frozen ranker once, on full hard-clamp labels only.
            _, tstr, tdelay = TRAIN_SCENARIO
            frozen_train = build_ranking_dataset(
                n_episodes=args.n_train, base_seed=seed * 1000,
                **common(tstr, tdelay),
            )
            frozen_ranker = train_lambdamart(frozen_train, random_state=seed)

            for scenario, strength, delay in SCENARIOS:
                test = build_ranking_dataset(
                    n_episodes=args.n_test,
                    base_seed=seed * 1000 + args.n_train,
                    **common(strength, delay),
                )
                # Scenario-matched ranker: retrained on this idealization,
                # the (train==test label model) condition from script 16.
                matched_train = build_ranking_dataset(
                    n_episodes=args.n_train,
                    base_seed=seed * 1000,
                    **common(strength, delay),
                )
                matched_ranker = train_lambdamart(matched_train, random_state=seed)

                frozen_net[scenario].append(
                    evaluate_ranker(frozen_ranker, test, arch, "frozen").loss_avoided_mean
                )
                matched_net[scenario].append(
                    evaluate_ranker(matched_ranker, test, arch, "matched").loss_avoided_mean
                )
                oracle_net[scenario].append(
                    evaluate_ranker(
                        _PerfectValueOracle(), test, arch, "oracle"
                    ).loss_avoided_mean
                )

        for scenario, _, _ in SCENARIOS:
            fr = _median(frozen_net[scenario])
            ma = _median(matched_net[scenario])
            orc = _median(oracle_net[scenario])
            # Fraction of the retrained ranker's value that the frozen ranker
            # keeps. Near 1.0 means the ranking is not label-model-specific.
            frozen_vs_matched = fr / ma if ma > 1e-9 else float("nan")
            rows.append({
                "archetype": arch,
                "scenario": scenario,
                "frozen_net_median": fr,
                "matched_net_median": ma,
                "oracle_net_median": orc,
                "frozen_vs_matched_retention": frozen_vs_matched,
                "frozen_vs_oracle": fr / orc if orc > 1e-9 else float("nan"),
                "matched_vs_oracle": ma / orc if orc > 1e-9 else float("nan"),
            })
            print(
                f"  {scenario:22s} frozen={fr:.4f} matched={ma:.4f} "
                f"oracle={orc:.4f} frozen/matched={frozen_vs_matched:.3f}",
                flush=True,
            )

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Headline: worst-case frozen-vs-matched retention on mismatched scenarios,
    # per archetype. The full_hard_clamp row is the matched control and is
    # excluded from the mismatch summary.
    summary = {}
    for arch in args.archetypes:
        mismatched = [
            r["frozen_vs_matched_retention"]
            for r in rows
            if r["archetype"] == arch and r["scenario"] != "full_hard_clamp"
            and np.isfinite(r["frozen_vs_matched_retention"])
        ]
        summary[arch] = {
            "min_frozen_vs_matched_on_mismatch": (
                float(np.min(mismatched)) if mismatched else float("nan")
            ),
            "mean_frozen_vs_matched_on_mismatch": (
                float(np.mean(mismatched)) if mismatched else float("nan")
            ),
        }
    (ROOT / args.summary_out).write_text(json.dumps(summary, indent=2) + "\n")
    print("\nsummary (frozen-vs-matched on mismatched idealizations):")
    print(json.dumps(summary, indent=2))
    print(f"\n[done] wrote {out_path}")


if __name__ == "__main__":
    main()
