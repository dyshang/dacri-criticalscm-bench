"""Select a reproducible DI episode for the paper's intervention walkthrough."""
from __future__ import annotations

import argparse
import csv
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

from dacri.archetypes import build_di
from dacri.bench import sample_event
from dacri.calibration import load_disruption_library
from dacri.calibration.backblaze import default_calibration
from dacri.losses import DILoss
from dacri.ranking import FEATURE_NAMES, SeverityOnlyRanker
from dacri.ranking.cost import shortest_path_to_sink
from dacri.ranking.harness import build_ranking_dataset, train_lambdamart


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-train", type=int, default=200)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--out", default="outputs/tables/table_x_walkthrough.csv")
    args = parser.parse_args()

    dag = build_di()
    cal = default_calibration(dag)
    templates = load_disruption_library("configs/disruptions_di.yaml")
    common = dict(
        dag=dag,
        cal=cal,
        templates=templates,
        loss_class=DILoss,
        loss_horizon=30,
        n_steps=120,
        cost_scale=0.3,
    )
    train = build_ranking_dataset(
        n_episodes=args.n_train,
        base_seed=args.seed * 1000,
        **common,
    )
    test = build_ranking_dataset(
        n_episodes=args.n_test,
        base_seed=args.seed * 1000 + args.n_train,
        **common,
    )
    ranker = train_lambdamart(train, random_state=args.seed)
    severity_ranker = SeverityOnlyRanker()
    buffer_node = "spare_buffer_level"

    choices = []
    for dp in test:
        ranked = ranker.rank(dp.feature_matrix, dp.candidates)
        top = ranked[0]
        top_idx = dp.candidates.index(top)
        argmax = dp.candidates[int(np.argmax(dp.y_labels))]
        root_value = (
            float(dp.y_labels[dp.candidates.index(dp.true_root)])
            if dp.true_root in dp.candidates
            else 0.0
        )
        buffer_value = float(dp.y_labels[dp.candidates.index(buffer_node)])
        top_value = float(dp.y_labels[top_idx])
        positive = top_value > 1e-9
        exact = float(top == argmax and positive)
        midstream = float(top not in {dp.true_root, buffer_node})
        separation = top_value - max(root_value, buffer_value)
        score = (
            exact * 100.0
            + float(positive) * 10.0
            + midstream * 2.0
            + separation / max(dp.no_action_loss, 1e-9)
        )
        choices.append((score, dp, ranked, top_value, root_value, buffer_value))

    _, dp, ranked, top_value, root_value, buffer_value = max(choices, key=lambda x: x[0])
    if top_value <= 0:
        raise RuntimeError("No positive-net-value walkthrough episode was found.")
    severity_ranked = severity_ranker.rank(dp.feature_matrix, dp.candidates)

    rng = np.random.default_rng(dp.episode_seed)
    template = templates[int(rng.integers(0, len(templates)))]
    event = sample_event(template, (120 // 4, 120 // 2), rng)
    detection_time = min(event.injection_time + 5, 119)

    rows = []
    for candidate in ranked:
        idx = dp.candidates.index(candidate)
        rows.append({
            "episode_seed": dp.episode_seed,
            "template": event.template_name,
            "true_root": dp.true_root,
            "injection_time": event.injection_time,
            "detection_time": detection_time,
            "no_action_loss": dp.no_action_loss,
            "candidate": candidate,
            "lambdamart_rank": ranked.index(candidate) + 1,
            "severity_rank": severity_ranked.index(candidate) + 1,
            "net_value": float(dp.y_labels[idx]),
            "normalized_net_value": float(dp.y_labels[idx] / dp.no_action_loss),
            "severity_feature": float(
                dp.feature_matrix[idx, FEATURE_NAMES.index("severity")]
            ),
            "distance_to_service_risk": shortest_path_to_sink(dag, candidate),
        })

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"episode={dp.episode_seed} template={event.template_name} "
        f"root={dp.true_root} injection={event.injection_time} detection={detection_time}",
        flush=True,
    )
    print(
        f"LM top={ranked[0]} net={top_value:.3f} "
        f"root net={root_value:.3f} buffer net={buffer_value:.3f}",
        flush=True,
    )
    print(f"[done] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
