"""§8.4 downstream utility: ranker performance under (true G, recovered Ĝ, no-graph).

For each archetype:
  1. Recover Ĝ on a clean trajectory using PCMCI.
  2. Build three ranking datasets that differ only in their candidate graph:
       - true_G        : candidates = ancestors of service node in the true G
       - recovered_Ghat: candidates = ancestors in Ĝ (with possible cycles)
       - no_graph      : candidates = all non-target nodes
  3. Train LambdaMART on each regime's train split.
  4. Evaluate on the corresponding test split.

The Ĝ-vs-no_graph gap quantifies the signal discovery contributes; the G-vs-Ĝ
gap quantifies the headroom available to a more accurate discovery method.

Saves:
    outputs/logs/run_downstream_<stamp>.log
    outputs/tables/table_iv_downstream_utility.csv
    outputs/raw/downstream_<archetype>_<regime>_<stamp>.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

from dacri.archetypes import build_di, build_se, build_cm
from dacri.bench import ARSimulator
from dacri.calibration import load_disruption_library
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.discovery import PCMCIDiscovery, discovered_to_temporal_dag
from dacri.losses import CMLoss, DILoss, SELoss
from dacri.ranking.harness import (
    build_ranking_dataset,
    evaluate_ranker,
    train_lambdamart,
)


ARCHETYPES = {
    "DI": {"build": build_di, "cal": di_cal, "loss_cls": DILoss,
           "disruption_yaml": "configs/disruptions_di.yaml",
           "horizon": 30, "n_steps": 120, "max_lag": 14, "discovery_steps": 400},
    "SE": {"build": build_se, "cal": se_cal, "loss_cls": SELoss,
           "disruption_yaml": "configs/disruptions_se.yaml",
           "horizon": 21, "n_steps": 120, "max_lag": 10, "discovery_steps": 400},
    "CM": {"build": build_cm, "cal": cm_cal, "loss_cls": CMLoss,
           "disruption_yaml": "configs/disruptions_cm.yaml",
           "horizon": 26, "n_steps": 156, "max_lag": 8, "discovery_steps": 400},
}


class _Tee:
    def __init__(self, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(log_path, "w")
        self._stdout = sys.stdout
        sys.stdout = self

    def write(self, s: str) -> None:
        self._stdout.write(s); self._stdout.flush()
        self._log.write(s); self._log.flush()

    def flush(self) -> None:
        self._stdout.flush(); self._log.flush()

    def close(self) -> None:
        sys.stdout = self._stdout; self._log.close()


def _build_dataset_regime(
    regime: str,
    dag,
    cal,
    templates,
    loss_cls,
    horizon,
    n_episodes,
    n_steps,
    seed,
    g_hat_dag=None,
):
    if regime == "true_G":
        return build_ranking_dataset(
            dag=dag, cal=cal, templates=templates, loss_class=loss_cls,
            loss_horizon=horizon, n_episodes=n_episodes,
            n_steps=n_steps, base_seed=seed,
        )
    if regime == "recovered_Ghat":
        return build_ranking_dataset(
            dag=dag, cal=cal, templates=templates, loss_class=loss_cls,
            loss_horizon=horizon, n_episodes=n_episodes,
            n_steps=n_steps, base_seed=seed,
            candidate_graph=g_hat_dag,
        )
    if regime == "no_graph":
        return build_ranking_dataset(
            dag=dag, cal=cal, templates=templates, loss_class=loss_cls,
            loss_horizon=horizon, n_episodes=n_episodes,
            n_steps=n_steps, base_seed=seed,
            use_all_nodes_as_candidates=True,
        )
    raise ValueError(regime)


def main(archetypes, n_train, n_test, seed, pc_alpha, out_dir):
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(out_dir)
    tee = _Tee(out_root / "logs" / f"run_downstream_{stamp}.log")
    try:
        print(f"run timestamp: {stamp}")
        print(f"archetypes: {archetypes}  train={n_train}  test={n_test}  seed={seed}  pc_alpha={pc_alpha}\n")

        rows = []
        for arch in archetypes:
            cfg = ARCHETYPES[arch]
            dag = cfg["build"]()
            cal = cfg["cal"](dag)
            templates = load_disruption_library(cfg["disruption_yaml"])

            print(f"=== {arch}  recovering Ĝ via PCMCI(pc_alpha={pc_alpha}) on {cfg['discovery_steps']} clean steps ===")
            clean = ARSimulator(dag, cal, seed=seed).simulate(cfg["discovery_steps"])
            pcmci = PCMCIDiscovery(max_lag=cfg["max_lag"], pc_alpha=pc_alpha)
            g_hat = pcmci.fit(clean.values, dag.nodes, max_lag=cfg["max_lag"])
            g_hat_dag = discovered_to_temporal_dag(
                g_hat, archetype=arch, time_unit=dag.time_unit, ar_order=dag.ar_order,
            )
            print(f"  Ĝ has {len(g_hat.edges)} edges (true: {len(dag.edges)})")

            for regime in ["true_G", "recovered_Ghat", "no_graph"]:
                print(f"\n[{arch}] regime={regime}  building train ({n_train}) + test ({n_test}) ...", flush=True)
                train = _build_dataset_regime(
                    regime, dag, cal, templates, cfg["loss_cls"], cfg["horizon"],
                    n_train, cfg["n_steps"], seed * 1000, g_hat_dag=g_hat_dag,
                )
                test = _build_dataset_regime(
                    regime, dag, cal, templates, cfg["loss_cls"], cfg["horizon"],
                    n_test, cfg["n_steps"], seed * 1000 + 500, g_hat_dag=g_hat_dag,
                )
                lm = train_lambdamart(train, random_state=seed)
                res = evaluate_ranker(lm, test, arch, f"lambdamart_{regime}")
                print(f"  T1={res.top1:.2f}  T3={res.top3:.2f}  T5={res.top5:.2f}  "
                      f"NDCG@5={res.ndcg5:.3f}  loss_avoided={res.loss_avoided_mean:.3f}")

                raw = out_root / "raw" / f"downstream_{arch}_{regime}_{stamp}.json"
                raw.parent.mkdir(parents=True, exist_ok=True)
                raw.write_text(json.dumps({
                    "archetype": arch, "regime": regime, "seed": seed,
                    "top1": res.top1, "top3": res.top3, "top5": res.top5,
                    "ndcg5": res.ndcg5,
                    "loss_avoided_mean": res.loss_avoided_mean,
                    "loss_avoided_std": res.loss_avoided_std,
                    "n_train_candidates_avg": (
                        sum(len(dp.candidates) for dp in train) / max(len(train), 1)
                    ),
                }, default=float))

                rows.append({
                    "archetype": arch, "regime": regime,
                    "n_train_candidates_avg": (
                        sum(len(dp.candidates) for dp in train) / max(len(train), 1)
                    ),
                    "top1": res.top1, "top3": res.top3, "top5": res.top5,
                    "ndcg5": res.ndcg5,
                    "loss_avoided_mean": res.loss_avoided_mean,
                    "loss_avoided_std": res.loss_avoided_std,
                })

        if rows:
            tbl = out_root / "tables" / "table_iv_downstream_utility.csv"
            tbl.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(tbl, index=False)
            print(f"\n[done] Table IV -> {tbl}")
            df = pd.DataFrame(rows)
            pivot = df.pivot(index="archetype", columns="regime", values="loss_avoided_mean")
            print("\nLoss-avoided summary (mean across test episodes):")
            print(pivot[["true_G", "recovered_Ghat", "no_graph"]].round(3).to_string())
    finally:
        tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archetypes", nargs="+", default=["DI", "SE", "CM"])
    parser.add_argument("--n-train", type=int, default=40)
    parser.add_argument("--n-test", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pc-alpha", type=float, default=0.05,
                        help="PCMCI significance threshold (smaller -> fewer false positives)")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()
    main(args.archetypes, args.n_train, args.n_test, args.seed, args.pc_alpha, args.out_dir)
