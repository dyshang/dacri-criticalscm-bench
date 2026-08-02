"""Stochastic intervention stress test (action plan section 5.3 / 5.5).

The brief partial/delayed sensitivity (script 16) uses one global strength and
a fixed delay. This test replaces the deterministic clamp with a stochastic
per-attempt response: efficacy drawn from a distribution, outright failure,
action delay, ramp-up, and temporary-with-decay windows. It then asks whether
the policy conclusions survive.

Two rankers per regime:
  - frozen: LambdaMART trained once on full-clamp labels, then applied to every
    regime without retraining (the deployable case);
  - matched: retrained on the regime's own labels (reference only).

A perfect-value oracle ranks by each regime's realized labels.

Reported per regime (all vs the same aligned episodes):
  - normalized net value (frozen / matched / oracle);
  - frozen retention vs the full-clamp regime;
  - frozen regret to the realized-response oracle;
  - oracle selection-shift rate: how often the value-optimal node differs from
    the full-clamp regime (does the response model reshuffle the best action);
  - no-action-optimal rate: how often no candidate has positive realized value;
  - frozen-negative rate: how often the frozen top-1 has negative realized net.

These regimes are assumption stress tests, not calibrated real-world values.

Usage:
    PYTHONPATH=. python scripts/research_scripts/26_stochastic_intervention.py
    PYTHONPATH=. python scripts/research_scripts/26_stochastic_intervention.py \
        --archetypes DI --seeds 0 1 2 --n-train 100 --n-test 100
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
from dacri.bench.intervention_response import REGIMES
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


def _median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=float)))


class _Oracle:
    name = "oracle"

    def rank_episode(self, dp):
        order = np.argsort(-np.asarray(dp.y_labels, dtype=float))
        return [dp.candidates[i] for i in order]


def _episode_argmax(dp) -> str:
    return dp.candidates[int(np.argmax(np.asarray(dp.y_labels, dtype=float)))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archetypes", nargs="+", default=["DI", "SE", "CM"], choices=ARCHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--n-train", type=int, default=100)
    parser.add_argument("--n-test", type=int, default=100)
    parser.add_argument("--out", default="outputs/tables/table_x_stochastic_intervention.csv")
    parser.add_argument(
        "--summary-out", default="outputs/tables/table_x_stochastic_intervention_summary.json"
    )
    args = parser.parse_args()

    rows: list[dict] = []
    summary: dict[str, dict] = {}

    for arch in args.archetypes:
        cfg = ARCHS[arch]
        dag = cfg["build"]()
        cal = cfg["cal"](dag)
        templates = load_disruption_library(cfg["yaml"])
        print(f"\n=== {arch} seeds={args.seeds} ===", flush=True)

        def dataset(n, base_seed, response_fn):
            return build_ranking_dataset(
                dag=dag, cal=cal, templates=templates,
                loss_class=cfg["loss"], loss_horizon=cfg["horizon"],
                n_episodes=n, n_steps=cfg["n_steps"], base_seed=base_seed,
                cost_scale=cfg["cost_scale"], intervention_response_fn=response_fn,
            )

        full_regime = REGIMES[0].sampler()  # full_clamp

        # Frozen ranker: trained once on full-clamp labels.
        frozen_by_seed = {}
        for seed in args.seeds:
            train = dataset(args.n_train, seed * 1000, full_regime)
            frozen_by_seed[seed] = train_lambdamart(train, random_state=seed)

        full_net = {}  # frozen net under full_clamp, per seed
        full_argmax = {}  # per-seed list of per-episode optimal node under full_clamp
        for seed in args.seeds:
            test_full = dataset(args.n_test, seed * 1000 + args.n_train, full_regime)
            full_net[seed] = evaluate_ranker(
                frozen_by_seed[seed], test_full, arch, "frozen"
            ).loss_avoided_mean
            full_argmax[seed] = [_episode_argmax(dp) for dp in test_full]

        for regime in REGIMES:
            response_fn = regime.sampler()
            fr_net, ma_net, orc_net, retention = [], [], [], []
            regret, sel_shift, no_action, frozen_neg = [], [], [], []
            for seed in args.seeds:
                test = dataset(args.n_test, seed * 1000 + args.n_train, response_fn)
                frozen = frozen_by_seed[seed]
                fr = evaluate_ranker(frozen, test, arch, "frozen").loss_avoided_mean
                matched = train_lambdamart(
                    dataset(args.n_train, seed * 1000, response_fn), random_state=seed
                )
                ma = evaluate_ranker(matched, test, arch, "matched").loss_avoided_mean
                orc = evaluate_ranker(_Oracle(), test, arch, "oracle").loss_avoided_mean

                fr_net.append(fr)
                ma_net.append(ma)
                orc_net.append(orc)
                retention.append(fr / full_net[seed] if full_net[seed] > 1e-9 else np.nan)
                regret.append((orc - fr) / orc if orc > 1e-9 else np.nan)

                # Per-episode diagnostics against the aligned full-clamp episodes.
                shifts, nacts, negs = [], [], []
                for i, dp in enumerate(test):
                    y = np.asarray(dp.y_labels, dtype=float)
                    regime_best = dp.candidates[int(np.argmax(y))]
                    shifts.append(regime_best != full_argmax[seed][i])
                    nacts.append(float(np.max(y)) <= 1e-9)
                    top1 = frozen.rank(dp.feature_matrix, dp.candidates)[0]
                    negs.append(y[dp.candidates.index(top1)] <= 1e-9)
                sel_shift.append(float(np.mean(shifts)))
                no_action.append(float(np.mean(nacts)))
                frozen_neg.append(float(np.mean(negs)))

            row = {
                "archetype": arch,
                "regime": regime.name,
                "frozen_net_median": _median(fr_net),
                "matched_net_median": _median(ma_net),
                "oracle_net_median": _median(orc_net),
                "frozen_retention_vs_full": _median(
                    [r for r in retention if np.isfinite(r)]
                ),
                "frozen_regret_to_oracle": _median(
                    [r for r in regret if np.isfinite(r)]
                ),
                "oracle_selection_shift_rate": _median(sel_shift),
                "no_action_optimal_rate": _median(no_action),
                "frozen_negative_rate": _median(frozen_neg),
            }
            rows.append(row)
            print(
                f"  {regime.name:16s} frozen={row['frozen_net_median']:.4f} "
                f"ret={row['frozen_retention_vs_full']:.3f} "
                f"regret={row['frozen_regret_to_oracle']:.3f} "
                f"sel_shift={row['oracle_selection_shift_rate']:.3f} "
                f"no_act={row['no_action_optimal_rate']:.3f} "
                f"neg={row['frozen_negative_rate']:.3f}",
                flush=True,
            )

        arch_rows = [r for r in rows if r["archetype"] == arch]
        worst_ret = min(
            r["frozen_retention_vs_full"]
            for r in arch_rows if r["regime"] != "full_clamp"
        )
        summary[arch] = {
            "min_frozen_retention_on_stochastic": worst_ret,
            "max_selection_shift": max(
                r["oracle_selection_shift_rate"]
                for r in arch_rows if r["regime"] != "full_clamp"
            ),
            "max_no_action_optimal": max(
                r["no_action_optimal_rate"] for r in arch_rows
            ),
        }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / args.summary_out).write_text(json.dumps(summary, indent=2) + "\n")
    print("\nsummary:", json.dumps(summary, indent=2))
    print(f"\n[done] wrote {out_path}")


if __name__ == "__main__":
    main()
