"""Causal-graph discovery on bench-clean trajectories (§8.4 intrinsic register).

Saves:
    outputs/logs/run_discovery_<stamp>.log
    outputs/tables/table_iii_graph_recovery.csv
    outputs/raw/discovery_<archetype>_<method>_seed<seed>_<stamp>.json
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
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.discovery import (
    available_discovery,
    edge_precision_recall_f1,
    lag_alignment_accuracy,
    structural_hamming_distance,
    top_k_edge_precision,
)


ARCHETYPES = {
    "DI": {"build": build_di, "cal": di_cal, "max_lag": 14},
    "SE": {"build": build_se, "cal": se_cal, "max_lag": 10},
    "CM": {"build": build_cm, "cal": cm_cal, "max_lag": 8},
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


def main(archetypes, methods, n_clean_steps, seeds, out_dir):
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(out_dir)
    tee = _Tee(out_root / "logs" / f"run_discovery_{stamp}.log")
    try:
        print(f"run timestamp: {stamp}")
        print(f"archetypes: {archetypes}  methods: {methods}  seeds: {seeds}")
        print(f"clean steps per seed: {n_clean_steps}\n")

        discovery_classes = available_discovery()
        rows = []
        for arch_name in archetypes:
            cfg = ARCHETYPES[arch_name]
            dag = cfg["build"]()
            cal = cfg["cal"](dag)
            print(f"=== {arch_name}  nodes={len(dag.nodes)}  true edges={len(dag.edges)}  max_lag={cfg['max_lag']} ===")
            for seed in seeds:
                sim = ARSimulator(dag, cal, seed=seed)
                traj = sim.simulate(n_clean_steps)
                x = traj.values
                for m in methods:
                    if m not in discovery_classes:
                        print(f"  skip {m}: not available"); continue
                    print(f"\n[{arch_name}] {m}  seed={seed}", flush=True)
                    cls = discovery_classes[m]
                    if m == "granger":
                        det = cls(max_lag=cfg["max_lag"])
                    elif m == "pcmci":
                        det = cls(max_lag=cfg["max_lag"])
                    else:
                        det = cls(max_lag=min(cfg["max_lag"], 8))
                    g_hat = det.fit(x, dag.nodes, max_lag=cfg["max_lag"])
                    shd = structural_hamming_distance(g_hat, dag)
                    prf = edge_precision_recall_f1(g_hat, dag)
                    lag_acc = lag_alignment_accuracy(g_hat, dag, tolerance=2)
                    top5 = top_k_edge_precision(g_hat, dag, k=5)
                    top10 = top_k_edge_precision(g_hat, dag, k=10)
                    print(f"  edges discovered: {len(g_hat.edges)}  (true: {len(dag.edges)})")
                    print(f"  SHD={shd}  edge-F1={prf['f1']:.3f}  P={prf['precision']:.3f}  R={prf['recall']:.3f}")
                    print(f"  lag-acc (±2)={lag_acc:.3f}  top-5={top5:.3f}  top-10={top10:.3f}")

                    raw = out_root / "raw" / f"discovery_{arch_name}_{m}_seed{seed}_{stamp}.json"
                    raw.parent.mkdir(parents=True, exist_ok=True)
                    raw.write_text(json.dumps({
                        "archetype": arch_name,
                        "method": m,
                        "seed": seed,
                        "edges": [{"src": e.src, "dst": e.dst, "lag": e.lag, "score": e.score}
                                  for e in g_hat.edges],
                    }))

                    rows.append({
                        "archetype": arch_name, "method": m, "seed": seed,
                        "n_discovered_edges": len(g_hat.edges),
                        "n_true_edges": len(dag.edges),
                        "shd": shd,
                        "edge_precision": prf["precision"],
                        "edge_recall": prf["recall"],
                        "edge_f1": prf["f1"],
                        "lag_alignment_accuracy_tol2": lag_acc,
                        "top5_precision": top5,
                        "top10_precision": top10,
                    })

        if rows:
            tbl = out_root / "tables" / "table_iii_graph_recovery.csv"
            tbl.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(tbl, index=False)
            print(f"\n[done] Table III -> {tbl}")
    finally:
        tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archetypes", nargs="+", default=["DI", "SE", "CM"])
    parser.add_argument("--methods", nargs="+", default=["granger", "pcmci", "dynotears"])
    parser.add_argument("--n-clean-steps", type=int, default=400)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()
    main(args.archetypes, args.methods, args.n_clean_steps, args.seeds, args.out_dir)
