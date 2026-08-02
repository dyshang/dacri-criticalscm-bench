"""Reproduce paper §VI-B intrinsic graph-recovery recall at pc_alpha=0.01.

03_run_discovery.py hardcodes PCMCI's default pc_alpha=0.05; the paper states
recall "at alpha = 0.01". This driver mirrors 03_run_discovery.py's setup
(n_clean_steps=400, per-archetype max_lag, seeds 0-4) but sets pc_alpha=0.01,
and reports per-archetype MEDIAN edge recall for Granger and PCMCI. Per-seed rows
and the medians are written to outputs/tables/table_x_discovery_recall_alpha01.csv,
which is the stored output behind the §VI-B recall sentence.

Paper values (§VI-B): PCMCI recall 0.750 / 0.444 / 0.667 (DI/SE/CM);
                      Granger recall 0.583 / 0.556 / 0.778 (DI/SE/CM).
"""
import csv
from pathlib import Path

import numpy as np
from dacri.archetypes import build_di, build_se, build_cm
from dacri.bench import ARSimulator
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.discovery import GrangerDiscovery, PCMCIDiscovery, edge_precision_recall_f1

ARCH = {
    "DI": dict(build=build_di, cal=di_cal, max_lag=14),
    "SE": dict(build=build_se, cal=se_cal, max_lag=10),
    "CM": dict(build=build_cm, cal=cm_cal, max_lag=8),
}
SEEDS = [0, 1, 2, 3, 4]
N_CLEAN = 400

OUT = Path("outputs/tables/table_x_discovery_recall_alpha01.csv")

rows = []
print("===== §VI-B intrinsic recall (pc_alpha=0.01, n_clean=400, seeds 0-4) =====", flush=True)
for arch, c in ARCH.items():
    dag = c["build"](); cal = c["cal"](dag); ml = c["max_lag"]
    g_rec, p_rec = [], []
    for seed in SEEDS:
        x = ARSimulator(dag, cal, seed=seed).simulate(N_CLEAN).values
        g = GrangerDiscovery(max_lag=ml).fit(x, dag.nodes, max_lag=ml)
        p = PCMCIDiscovery(max_lag=ml, pc_alpha=0.01).fit(x, dag.nodes, max_lag=ml)
        g_rec.append(edge_precision_recall_f1(g, dag)["recall"])
        p_rec.append(edge_precision_recall_f1(p, dag)["recall"])
        rows.append([arch, seed, N_CLEAN, ml, g_rec[-1], p_rec[-1]])
        print(f"  [{arch}] seed={seed} granger_R={g_rec[-1]:.3f} pcmci_R={p_rec[-1]:.3f}", flush=True)
    rows.append([arch, "median", N_CLEAN, ml, float(np.median(g_rec)), float(np.median(p_rec))])
    print(f"=> {arch}: Granger median recall={np.median(g_rec):.3f}  "
          f"PCMCI median recall={np.median(p_rec):.3f}\n", flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow(
        ["archetype", "seed", "n_clean_steps", "max_lag", "granger_recall", "pcmci_recall"]
    )
    writer.writerows(rows)
print(f"[done] -> {OUT}", flush=True)
