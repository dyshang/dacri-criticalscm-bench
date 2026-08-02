"""Audit the benchmark's operating scale against its calibration.

Two checks, both reproducible without API access or training:

1. Operating point. For each node, compare the calibrated mean/std against the
   dispersion the AR simulator actually produces under undisrupted operation.
   The loss-bearing service-risk nodes are driven by edge propagation rather
   than by calibration, and their realized dispersion is orders of magnitude
   above the calibrated std.

2. Feasibility saturation. The feasibility scalar
   phi = clip(1 - alpha * |x - mu| / sigma, floor, 1) divides by the
   *calibrated* sigma. Where realized dispersion greatly exceeds that sigma,
   |x - mu| / sigma is large for ordinary fluctuations and phi is pinned at
   its floor, which makes the alpha sweep inert for those candidates.

Run:
    uv run python scripts/research_scripts/23_benchmark_scale_audit.py
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dacri.archetypes import build_cm, build_di, build_se
from dacri.bench import ARSimulator, sample_event
from dacri.calibration import load_disruption_library
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.ranking.candidates import SERVICE_RISK_NODE
from dacri.ranking.features import intervention_feasibility

ARCHS = {
    "DI": {"build": build_di, "cal": di_cal,
           "yaml": "configs/disruptions_di.yaml", "n_steps": 120},
    "SE": {"build": build_se, "cal": se_cal,
           "yaml": "configs/disruptions_se.yaml", "n_steps": 120},
    "CM": {"build": build_cm, "cal": cm_cal,
           "yaml": "configs/disruptions_cm.yaml", "n_steps": 156},
}


def operating_point(n_seeds: int) -> pd.DataFrame:
    rows = []
    for arch, cfg in ARCHS.items():
        dag = cfg["build"]()
        cal = cfg["cal"](dag)
        service = SERVICE_RISK_NODE[arch]
        trajectories = [
            ARSimulator(dag, cal, seed=s).simulate(cfg["n_steps"])
            for s in range(n_seeds)
        ]
        for node in dag.nodes:
            values = np.concatenate([t.node(node) for t in trajectories])
            cal_std = float(cal[node].std)
            rows.append({
                "archetype": arch,
                "node": node,
                "is_service_risk_node": node == service,
                "calibrated_mean": float(cal[node].mean),
                "simulated_mean": float(values.mean()),
                "calibrated_std": cal_std,
                "simulated_std": float(values.std()),
                "dispersion_ratio": (
                    float(values.std() / cal_std) if cal_std > 0 else float("nan")
                ),
                "mean_drift_in_calibrated_std": (
                    float(abs(values.mean() - cal[node].mean) / cal_std)
                    if cal_std > 0 else float("nan")
                ),
            })
    return pd.DataFrame(rows)


def feasibility_saturation(
    n_episodes: int, alpha: float, floor: float
) -> pd.DataFrame:
    rows = []
    for arch, cfg in ARCHS.items():
        dag = cfg["build"]()
        cal = cfg["cal"](dag)
        templates = load_disruption_library(cfg["yaml"])
        service = SERVICE_RISK_NODE[arch]
        candidates = sorted(dag.ancestors(service))
        n_steps = cfg["n_steps"]
        values: dict[str, list[float]] = {c: [] for c in candidates}
        disruption_targets: set[str] = set()

        for episode in range(n_episodes):
            rng = np.random.default_rng(episode)
            template = templates[int(rng.integers(0, len(templates)))]
            event = sample_event(template, (n_steps // 4, n_steps // 2), rng)
            disruption_targets.add(event.target_node)
            trajectory = ARSimulator(dag, cal, seed=episode).simulate(
                n_steps, disruption_schedule=[event]
            )
            det = min(event.injection_time + 5, n_steps - 1)
            order = list(trajectory.node_order)
            for candidate in candidates:
                level = float(trajectory.values[det, order.index(candidate)])
                values[candidate].append(
                    intervention_feasibility(
                        level=level,
                        mean=cal[candidate].mean,
                        std=cal[candidate].std,
                        alpha=alpha,
                        floor=floor,
                    )
                )

        for candidate in candidates:
            phi = np.array(values[candidate])
            rows.append({
                "archetype": arch,
                "candidate": candidate,
                "is_disruption_target": candidate in disruption_targets,
                "mean_phi": float(phi.mean()),
                "frac_at_floor": float((phi <= floor + 1e-9).mean()),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--n-episodes", type=int, default=60)
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument("--floor", type=float, default=0.1)
    parser.add_argument("--out-dir", default="outputs/tables")
    args = parser.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    scale = operating_point(args.n_seeds)
    scale.to_csv(out_dir / "table_x_operating_point_audit.csv", index=False)

    phi = feasibility_saturation(args.n_episodes, args.alpha, args.floor)
    phi.to_csv(out_dir / "table_x_feasibility_saturation.csv", index=False)

    service_rows = scale[scale.is_service_risk_node]
    summary = {
        "service_risk_nodes": [
            {
                "archetype": r.archetype,
                "node": r.node,
                "calibrated_std": r.calibrated_std,
                "simulated_std": r.simulated_std,
                "dispersion_ratio": r.dispersion_ratio,
            }
            for r in service_rows.itertuples()
        ],
        "phi_pinned_at_floor_overall": {
            arch: float(group.frac_at_floor.mean())
            for arch, group in phi.groupby("archetype")
        },
        "phi_pinned_at_floor_for_disruption_targets": {
            arch: float(group[group.is_disruption_target].frac_at_floor.mean())
            for arch, group in phi.groupby("archetype")
        },
        "settings": {
            "alpha": args.alpha, "floor": args.floor,
            "n_seeds": args.n_seeds, "n_episodes": args.n_episodes,
        },
    }
    (out_dir / "table_x_scale_audit_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    pd.set_option("display.width", 200)
    print("=== Service-risk nodes: realized dispersion vs calibration ===")
    print(service_rows[[
        "archetype", "node", "calibrated_std", "simulated_std",
        "dispersion_ratio", "mean_drift_in_calibrated_std",
    ]].to_string(index=False))
    print("\n=== Feasibility pinned at floor (fraction of candidate-episodes) ===")
    print(phi.sort_values(
        ["archetype", "frac_at_floor"], ascending=[True, False]
    ).to_string(index=False))
    print("\noverall:", json.dumps(summary["phi_pinned_at_floor_overall"], indent=2))
    print("disruption targets:", json.dumps(
        summary["phi_pinned_at_floor_for_disruption_targets"], indent=2))
    print(f"\n[done] wrote scale-audit tables under {out_dir}")


if __name__ == "__main__":
    main()
