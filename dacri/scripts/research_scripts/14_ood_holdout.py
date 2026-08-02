"""Out-of-distribution (held-out-disruption) generalization test.

Reviewer question (addressed here): does the decision-aware ranker learn a
*generalizable* decision structure, or does it merely fit the specific disruption
templates in CriticalSCM-Bench v1's library?

Protocol — paired leave-one-disruption-template-out (LOTO). Each archetype ships
three disruption templates. For each held-out template t_h we train LambdaMART on
episodes drawn only from the other templates. The same fitted model is evaluated
on fresh episodes from (a) the two seen templates and (b) t_h. This paired control
isolates disruption novelty without changing the fitted model. We average over
three folds and seeds. The constant-buffer policy is reported on each OOD test set
as a structural reference.

Retention = OOD metric / in-domain metric. Retention near 1.0 means the learned
ranker transfers to unseen disruption types; retention well below 1.0 means it was
fitting the training disruptions.

Usage (from the dacri/ package root, with the runtime deps installed):

    python scripts/research_scripts/14_ood_holdout.py                          # DI SE CM, seeds 0-2
    python scripts/research_scripts/14_ood_holdout.py --archetypes DI --seeds 0
    python scripts/research_scripts/14_ood_holdout.py --n-train 200 --n-test 200 --seeds 0 1 2

Writes outputs/tables/table_x_ood_holdout.csv and prints a summary.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dacri.archetypes import build_di, build_se, build_cm
from dacri.calibration import load_disruption_library
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.losses import CMLoss, DILoss, SELoss
from dacri.ranking import ConstantBufferRanker
from dacri.ranking.harness import (
    build_ranking_dataset,
    evaluate_ranker,
    train_lambdamart,
)

ARCHS = {
    "DI": {"build": build_di, "cal": di_cal, "loss": DILoss,
           "yaml": "configs/disruptions_di.yaml", "horizon": 30, "n_steps": 120,
           "buffer": "spare_buffer_level", "cost_scale": 0.3},
    "SE": {"build": build_se, "cal": se_cal, "loss": SELoss,
           "yaml": "configs/disruptions_se.yaml", "horizon": 21, "n_steps": 120,
           "buffer": "component_inventory", "cost_scale": 0.3},
    "CM": {"build": build_cm, "cal": cm_cal, "loss": CMLoss,
           "yaml": "configs/disruptions_cm.yaml", "horizon": 26, "n_steps": 156,
           "buffer": "stockpile_buffer", "cost_scale": 0.1},
}


def _build(cfg, templates, n_eps, base_seed):
    return build_ranking_dataset(
        dag=cfg["_dag"], cal=cfg["_cal"], templates=templates,
        loss_class=cfg["loss"], loss_horizon=cfg["horizon"],
        n_episodes=n_eps, n_steps=cfg["n_steps"], base_seed=base_seed,
        cost_scale=cfg["cost_scale"],
    )


def main(archetypes, seeds, n_train, n_test, out_dir):
    rows = []
    for arch in archetypes:
        cfg = ARCHS[arch]
        cfg["_dag"] = cfg["build"]()
        cfg["_cal"] = cfg["cal"](cfg["_dag"])
        templates = load_disruption_library(cfg["yaml"])
        tnames = [t.name for t in templates]
        print(f"\n=== {arch}  templates={tnames}  seeds={seeds}  "
              f"train={n_train} test={n_test} ===", flush=True)

        for seed in seeds:
            # OOD folds: fit once on two templates, then compare seen vs unseen.
            for h, t_h in enumerate(templates):
                train_t = [templates[j] for j in range(len(templates)) if j != h]
                fold_base = seed * 100_000 + h * 10_000
                train_ood = _build(cfg, train_t, n_train, fold_base)
                test_seen = _build(cfg, train_t, n_test, fold_base + n_train)
                test_ood = _build(
                    cfg, [t_h], n_test, fold_base + n_train + n_test
                )
                lm_ood = train_lambdamart(train_ood, random_state=seed)
                r_seen = evaluate_ranker(
                    lm_ood, test_seen, arch, "lambdamart_seen"
                )
                r_ood = evaluate_ranker(lm_ood, test_ood, arch, "lambdamart_ood")
                cb = ConstantBufferRanker(buffer_node=cfg["buffer"]).fit()
                r_cb = evaluate_ranker(cb, test_ood, arch, "constant_buffer_ood")
                print(f"  seed {seed}  OOD hold-out '{t_h.name}'  "
                      f"seen net={r_seen.loss_avoided_mean:.3f}  "
                      f"LM: Top3={r_ood.top3:.3f} NDCG5={r_ood.ndcg5:.3f} "
                      f"net={r_ood.loss_avoided_mean:.3f}  | "
                      f"const-buffer net={r_cb.loss_avoided_mean:.3f}", flush=True)
                rows.append(dict(archetype=arch, seed=seed, regime="in_domain",
                                 held_out=t_h.name, ranker="lambdamart",
                                 top3=r_seen.top3, ndcg5=r_seen.ndcg5,
                                 net_value=r_seen.loss_avoided_mean))
                rows.append(dict(archetype=arch, seed=seed, regime="ood",
                                 held_out=t_h.name, ranker="lambdamart",
                                 top3=r_ood.top3, ndcg5=r_ood.ndcg5,
                                 net_value=r_ood.loss_avoided_mean))
                rows.append(dict(archetype=arch, seed=seed, regime="ood",
                                 held_out=t_h.name, ranker="constant_buffer",
                                 top3=r_cb.top3, ndcg5=r_cb.ndcg5,
                                 net_value=r_cb.loss_avoided_mean))

    df = pd.DataFrame(rows)
    out = Path(out_dir) / "tables" / "table_x_ood_holdout.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    # Summary: per archetype, in-domain vs OOD (LambdaMART), and retention.
    print("\n================ OOD SUMMARY (mean over seeds x folds) ================")
    print(f"{'arch':4} {'metric':12} {'in-domain':>10} {'OOD (LM)':>10} "
          f"{'retention':>10} {'OOD const-buf':>14}")
    for arch in archetypes:
        a = df[df.archetype == arch]
        for metric in ("net_value", "top3", "ndcg5"):
            ind = a[(a.regime == "in_domain")][metric].mean()
            ood_lm = a[(a.regime == "ood") & (a.ranker == "lambdamart")][metric].mean()
            ood_cb = a[(a.regime == "ood") & (a.ranker == "constant_buffer")][metric].mean()
            ret = ood_lm / ind if ind else float("nan")
            print(f"{arch:4} {metric:12} {ind:10.3f} {ood_lm:10.3f} "
                  f"{ret:9.0%}  {ood_cb:14.3f}")
    print(f"\n[done] -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archetypes", nargs="+", default=["DI", "SE", "CM"],
                   choices=["DI", "SE", "CM"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--n-train", type=int, default=200)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--out-dir", default="outputs")
    a = p.parse_args()
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"OOD held-out-disruption run {stamp}")
    main(a.archetypes, a.seeds, a.n_train, a.n_test, a.out_dir)
