"""Controlled lag-mismatch transfer test (action plan section 3.6).

Reviewers noted that the CM held-out / schema-transfer drop was attributed to a
day-to-week lag-regime gap that was never isolated. Schema transfer moves many
things at once (topology, calibration, cost scale, horizon), so it cannot
support a lag-specific mechanism.

This experiment varies only the lag regime. Everything else is held fixed:
topology, edge weights, calibration, cost, disruption templates, and the
feature schema the ranker was trained against. For a scale factor f, every
edge lag in the simulator is multiplied by f (rounded, floored at one step),
so the realized dynamics run on a stretched or compressed timescale. The
candidate graph used for edge features stays at the original schema, so a
frozen ranker faces exactly a lag-regime mismatch: it assumes the trained
timescale while the dynamics use another.

Protocol (per section 3.6):
  - freeze the DI-trained ranker (trained at f = 1.0);
  - evaluate transfer retention at several pre-specified lag factors;
  - test whether retention changes monotonically with lag mismatch;
  - report a null or non-monotonic result without restoring a causal claim.

A scenario-matched ranker (retrained at each f) and a perfect-value oracle are
included for reference.

Usage:
    PYTHONPATH=. python scripts/research_scripts/25_lag_mismatch.py
    PYTHONPATH=. python scripts/research_scripts/25_lag_mismatch.py \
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
from scipy.stats import spearmanr

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRanker was fitted with feature names",
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dacri.archetypes import build_cm, build_di, build_se
from dacri.bench.graph import Edge, LagDistribution, TemporalDAG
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

# Lag factors. 1.0 is the trained regime; others are pre-specified mismatches.
LAG_FACTORS = [0.5, 0.75, 1.0, 1.5, 2.0]


def _scale_lag(lag: LagDistribution, factor: float) -> LagDistribution:
    """Scale a lag distribution by ``factor``, rounding to whole steps and
    keeping every lag at least one step."""
    def s(v: float) -> int:
        return max(1, int(round(v * factor)))

    if lag.kind == "constant":
        return LagDistribution("constant", {"value": s(lag.params["value"])})
    if lag.kind == "uniform":
        low = s(lag.params["low"])
        high = max(low, s(lag.params["high"]))
        return LagDistribution("uniform", {"low": low, "high": high})
    if lag.kind == "discrete":
        return LagDistribution("discrete", {
            "values": [s(v) for v in lag.params["values"]],
            "probs": list(lag.params["probs"]),
        })
    raise ValueError(lag.kind)


def _scale_dag_lags(dag: TemporalDAG, factor: float) -> TemporalDAG:
    """Copy the DAG with every edge lag scaled. Topology and weights unchanged."""
    scaled_edges = [
        Edge(src=e.src, dst=e.dst, weight=e.weight, lag=_scale_lag(e.lag, factor))
        for e in dag.edges
    ]
    return TemporalDAG(
        archetype=dag.archetype,
        nodes=list(dag.nodes),
        edges=scaled_edges,
        time_unit=dag.time_unit,
        ar_order=dag.ar_order,
        seasonal_period=dag.seasonal_period,
    )


def _median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=float)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archetypes", nargs="+", default=["DI"], choices=ARCHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--n-train", type=int, default=100)
    parser.add_argument("--n-test", type=int, default=100)
    parser.add_argument("--out", default="outputs/tables/table_x_lag_mismatch.csv")
    parser.add_argument(
        "--summary-out", default="outputs/tables/table_x_lag_mismatch_summary.json"
    )
    args = parser.parse_args()

    rows: list[dict] = []
    summary: dict[str, dict] = {}

    for arch in args.archetypes:
        cfg = ARCHS[arch]
        base_dag = cfg["build"]()
        cal = cfg["cal"](base_dag)
        templates = load_disruption_library(cfg["yaml"])
        print(
            f"\n=== {arch} train={args.n_train} test={args.n_test} "
            f"seeds={args.seeds} ===",
            flush=True,
        )

        # Feature schema is fixed at the original graph for every factor.
        schema_graph = base_dag

        def dataset(dag_for_sim, n, base_seed):
            return build_ranking_dataset(
                dag=dag_for_sim, cal=cal, templates=templates,
                loss_class=cfg["loss"], loss_horizon=cfg["horizon"],
                n_episodes=n, n_steps=cfg["n_steps"], base_seed=base_seed,
                cost_scale=cfg["cost_scale"], candidate_graph=schema_graph,
            )

        # Freeze the ranker trained on the original (f = 1.0) lag regime.
        frozen_by_seed = {}
        for seed in args.seeds:
            train = dataset(base_dag, args.n_train, seed * 1000)
            frozen_by_seed[seed] = train_lambdamart(train, random_state=seed)

        per_factor_frozen_ret = {}      # frozen net vs its own f=1.0 net
        per_factor_frozen_vs_matched = {}  # frozen vs retrained-at-f (isolates mismatch)
        base_net = {}  # frozen net at f=1.0, per seed, for retention denominator

        # First pass at f = 1.0 establishes the retention baseline per seed.
        for seed in args.seeds:
            test1 = dataset(base_dag, args.n_test, seed * 1000 + args.n_train)
            base_net[seed] = evaluate_ranker(
                frozen_by_seed[seed], test1, arch, "frozen"
            ).loss_avoided_mean

        for factor in LAG_FACTORS:
            sim_dag = base_dag if factor == 1.0 else _scale_dag_lags(base_dag, factor)
            frozen_net, matched_net, oracle_net, frozen_ret = [], [], [], []
            for seed in args.seeds:
                test = dataset(sim_dag, args.n_test, seed * 1000 + args.n_train)
                fr = evaluate_ranker(
                    frozen_by_seed[seed], test, arch, "frozen"
                ).loss_avoided_mean
                matched_train = dataset(sim_dag, args.n_train, seed * 1000)
                matched = train_lambdamart(matched_train, random_state=seed)
                ma = evaluate_ranker(matched, test, arch, "matched").loss_avoided_mean

                class _Oracle:
                    name = "oracle"
                    def rank_episode(self, dp):
                        order = np.argsort(-np.asarray(dp.y_labels, dtype=float))
                        return [dp.candidates[i] for i in order]

                orc = evaluate_ranker(_Oracle(), test, arch, "oracle").loss_avoided_mean
                frozen_net.append(fr)
                matched_net.append(ma)
                oracle_net.append(orc)
                frozen_ret.append(fr / base_net[seed] if base_net[seed] > 1e-9 else np.nan)

            fr_med = _median(frozen_net)
            ma_med = _median(matched_net)
            ret_med = _median([r for r in frozen_ret if np.isfinite(r)])
            # Frozen vs matched isolates ranker mismatch from the dynamics-scale
            # change: a retrained ranker sees the same scaled dynamics, so any
            # frozen shortfall relative to it is specifically the lag-regime gap.
            fvm = fr_med / ma_med if ma_med > 1e-9 else float("nan")
            per_factor_frozen_ret[factor] = ret_med
            per_factor_frozen_vs_matched[factor] = fvm
            rows.append({
                "archetype": arch,
                "lag_factor": factor,
                "lag_mismatch": abs(np.log2(factor)),
                "frozen_net_median": fr_med,
                "matched_net_median": ma_med,
                "oracle_net_median": _median(oracle_net),
                "frozen_retention_vs_f1": ret_med,
                "frozen_vs_matched": fvm,
            })
            print(
                f"  f={factor:<4}  frozen={fr_med:.4f}  matched={ma_med:.4f}  "
                f"frozen/matched={fvm:.3f}  ret_vs_f1={ret_med:.3f}",
                flush=True,
            )

        # Monotonicity on the isolating metric: does the frozen ranker fall
        # behind a retrained one as lag mismatch grows? Correlate frozen/matched
        # against mismatch magnitude across the non-unit factors. A clean
        # monotone lag effect is a strong NEGATIVE rho.
        mism, fvm_vals = [], []
        for f in LAG_FACTORS:
            if f == 1.0:
                continue
            mism.append(abs(np.log2(f)))
            fvm_vals.append(per_factor_frozen_vs_matched[f])
        rho, pval = spearmanr(mism, fvm_vals) if len(set(mism)) > 1 else (np.nan, np.nan)
        summary[arch] = {
            "frozen_vs_matched_by_factor": {
                str(f): per_factor_frozen_vs_matched[f] for f in LAG_FACTORS
            },
            "retention_vs_f1_by_factor": {
                str(f): per_factor_frozen_ret[f] for f in LAG_FACTORS
            },
            "spearman_frozen_vs_matched_vs_mismatch": float(rho) if np.isfinite(rho) else None,
            "spearman_p": float(pval) if np.isfinite(pval) else None,
            "monotone_lag_effect": bool(np.isfinite(rho) and rho <= -0.8),
        }
        print(
            f"  spearman(frozen/matched vs mismatch) = {rho:.3f} (p={pval:.3f}); "
            f"monotone lag effect: {summary[arch]['monotone_lag_effect']}",
            flush=True,
        )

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
