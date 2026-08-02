"""No-action policy under faithful cost accounting (action plan §5.5 v2 demo).

The stochastic stress test (script 26) showed the learned policy's realized net
value falling under attenuated interventions. Two features of the benchmark
mask what is actually happening:

  1. Net labels are floored at zero (harness) and the metric floors again
     (metrics.total_loss_avoided), so an intervention that costs more than it
     recovers scores 0, not negative. Failed or wasteful actions are free in
     the current metric.
  2. The policy is forced to act every episode; there is no no-action option.

This script removes both masks to demonstrate the v2 fix concretely rather than
just promising it.

Faithful accounting: the realized net of the policy's chosen action is the
PRE-floor net (harness now exposes ``net_labels_unfloored``), normalized by
no-action loss. A failed or wasteful action scores negative.

Three policies, all using the same frozen full-clamp-trained ranker:
  - always_act: take the top-ranked candidate every episode;
  - oracle_abstain: act only when the chosen candidate's true net is positive
    (not deployable; the ceiling on what abstention can recover);
  - deployable_abstain: act only when the top candidate's predicted ranker
    score clears a threshold calibrated out of fold on same-regime training
    data (deployable; uses no test labels).

If always_act goes negative under stochastic regimes while abstention recovers
to at least zero, a no-action option is demonstrably necessary and sufficient
to avoid the losses that v1's floor was hiding.

Usage:
    PYTHONPATH=. python scripts/research_scripts/27_no_action_faithful.py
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
from dacri.ranking.harness import build_ranking_dataset, train_lambdamart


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


def _median(values) -> float:
    return float(np.median(np.asarray(values, dtype=float)))


def _top_pick(ranker, dp):
    """Top candidate and its predicted score under a trained ranker."""
    scores = ranker.score(dp.feature_matrix)
    idx = int(np.argmax(scores))
    return idx, float(scores[idx])


def _faithful_net(dp, idx) -> float:
    """Pre-floor net of candidate ``idx``, normalized by no-action loss."""
    raw = float(dp.net_labels_unfloored[idx])
    return raw / dp.no_action_loss if dp.no_action_loss > 0 else raw


def _calibrate_threshold(ranker, train_dps) -> float:
    """Deployable abstention threshold on the top candidate's predicted score.

    Sweep candidate thresholds (the observed top-scores) and pick the one that
    maximizes total faithful net under "act iff top-score >= threshold". Uses
    training labels and predicted scores only; no test information.
    """
    pairs = []
    for dp in train_dps:
        idx, score = _top_pick(ranker, dp)
        pairs.append((score, _faithful_net(dp, idx)))
    if not pairs:
        return -np.inf
    pairs.sort()  # by score ascending
    scores = np.array([p[0] for p in pairs])
    nets = np.array([p[1] for p in pairs])
    # Suffix sum of net when acting on everything at or above each cut point.
    suffix = np.concatenate([np.cumsum(nets[::-1])[::-1], [0.0]])
    best_i = int(np.argmax(suffix))
    # Threshold sits just below the first acted score (or +inf if act on none).
    if best_i == len(scores):
        return float("inf")
    return float(scores[best_i] - 1e-9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archetypes", nargs="+", default=["DI", "SE", "CM"], choices=ARCHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-train", type=int, default=100)
    parser.add_argument("--n-test", type=int, default=100)
    parser.add_argument("--out", default="outputs/tables/table_x_no_action_faithful.csv")
    parser.add_argument(
        "--summary-out", default="outputs/tables/table_x_no_action_faithful_summary.json"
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

        full_regime = REGIMES[0].sampler()
        frozen_by_seed = {}
        for seed in args.seeds:
            frozen_by_seed[seed] = train_lambdamart(
                dataset(args.n_train, seed * 1000, full_regime), random_state=seed
            )

        for regime in REGIMES:
            response_fn = regime.sampler()
            always, floored, oracle, deploy = [], [], [], []
            abstain_rate, neg_action_rate = [], []
            for seed in args.seeds:
                ranker = frozen_by_seed[seed]
                # Deployable threshold calibrated out of fold on same-regime
                # training data (disjoint from the test seeds).
                calib = dataset(args.n_train, seed * 1000, response_fn)
                threshold = _calibrate_threshold(ranker, calib)

                test = dataset(args.n_test, seed * 1000 + args.n_train, response_fn)
                a_net, f_net, o_net, d_net = [], [], [], []
                n_abstain, n_neg = 0, 0
                for dp in test:
                    idx, score = _top_pick(ranker, dp)
                    net = _faithful_net(dp, idx)
                    floored_net = max(net, 0.0)
                    a_net.append(net)
                    f_net.append(floored_net)
                    # Oracle abstention: act only if the pick truly helps.
                    o_net.append(net if net > 0 else 0.0)
                    # Deployable abstention on predicted score.
                    if score >= threshold:
                        d_net.append(net)
                        if net < 0:
                            n_neg += 1
                    else:
                        d_net.append(0.0)
                        n_abstain += 1
                always.append(np.mean(a_net))
                floored.append(np.mean(f_net))
                oracle.append(np.mean(o_net))
                deploy.append(np.mean(d_net))
                abstain_rate.append(n_abstain / len(test))
                neg_action_rate.append(n_neg / len(test))

            row = {
                "archetype": arch,
                "regime": regime.name,
                "always_act_faithful": _median(always),
                "always_act_floored": _median(floored),
                "oracle_abstain_faithful": _median(oracle),
                "deployable_abstain_faithful": _median(deploy),
                "deployable_abstain_rate": _median(abstain_rate),
                "deployable_negative_action_rate": _median(neg_action_rate),
            }
            rows.append(row)
            print(
                f"  {regime.name:16s} always={row['always_act_faithful']:+.4f} "
                f"floored={row['always_act_floored']:.4f} "
                f"oracle_abst={row['oracle_abstain_faithful']:+.4f} "
                f"deploy_abst={row['deployable_abstain_faithful']:+.4f} "
                f"abst_rate={row['deployable_abstain_rate']:.2f} "
                f"neg_act={row['deployable_negative_action_rate']:.2f}",
                flush=True,
            )

        arch_rows = [r for r in rows if r["archetype"] == arch]
        stoch = [r for r in arch_rows if r["regime"] != "full_clamp"]
        summary[arch] = {
            "min_always_act_faithful_stochastic": min(
                r["always_act_faithful"] for r in stoch
            ),
            "always_act_ever_negative": any(
                r["always_act_faithful"] < 0 for r in stoch
            ),
            "deployable_recovers_nonnegative": all(
                r["deployable_abstain_faithful"] >= -1e-9 for r in stoch
            ),
            "min_deployable_abstain_faithful_stochastic": min(
                r["deployable_abstain_faithful"] for r in stoch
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
