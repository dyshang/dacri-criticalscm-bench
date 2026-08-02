"""Train + evaluate root-cause rankers on bench episodes (§8.5 + §8.6 ablation).

Saves:
    outputs/logs/run_ranker_<stamp>.log
    outputs/tables/table_v_ranking.csv
    outputs/tables/table_vi_ablation.csv
    outputs/raw/ranker_<archetype>_<method>_seed<seed>_<stamp>.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dacri.archetypes import build_di, build_se, build_cm
from dacri.calibration import load_disruption_library
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.losses import CMLoss, DILoss, SELoss
from dacri.ranking import (
    ConstantBufferRanker,
    CorrelationOnlyRanker,
    EqualWeightRanker,
    FEATURE_NAMES,
    HumanRuleRanker,
    SeverityOnlyRanker,
    TrainSelectedStaticRanker,
    TrueRootRanker,
)
from dacri.ranking.candidates import SERVICE_RISK_NODE
from dacri.ranking.harness import (
    build_ranking_dataset,
    evaluate_ranker,
    train_lambdamart,
)


ARCHETYPES = {
    "DI": {"build": build_di, "cal": di_cal, "loss_cls": DILoss,
           "disruption_yaml": "configs/disruptions_di.yaml", "horizon": 30, "n_steps": 120,
           "cost_scale": 0.3},
    "SE": {"build": build_se, "cal": se_cal, "loss_cls": SELoss,
           "disruption_yaml": "configs/disruptions_se.yaml", "horizon": 21, "n_steps": 120,
           "cost_scale": 0.3},
    "CM": {"build": build_cm, "cal": cm_cal, "loss_cls": CMLoss,
           "disruption_yaml": "configs/disruptions_cm.yaml", "horizon": 26, "n_steps": 156,
           "cost_scale": 0.1},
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


# Strongest direct driver of each archetype's loss sink — the constant-policy
# leverage point (§8.5). Used by the constant_buffer baseline.
BUFFER_NODE = {
    "DI": "spare_buffer_level",
    "SE": "component_inventory",
    "CM": "stockpile_buffer",
}


def _instantiate_baseline(name: str, dag, target_node: str, arch_name: str | None = None):
    if name == "severity_only":
        return SeverityOnlyRanker()
    if name == "correlation_only":
        return CorrelationOnlyRanker()
    if name == "equal_weight":
        return EqualWeightRanker()
    if name == "human_rule":
        return HumanRuleRanker(dag=dag, target_node=target_node).fit()
    if name == "constant_buffer":
        return ConstantBufferRanker(buffer_node=BUFFER_NODE[arch_name]).fit()
    if name == "train_selected_static":
        return TrainSelectedStaticRanker()
    if name == "true_root":
        return TrueRootRanker()
    raise KeyError(name)


def _drop_feature(dataset, feature_to_drop: str):
    idx = FEATURE_NAMES.index(feature_to_drop)
    out = []
    for dp in dataset:
        from dacri.ranking.harness import RankingDataPoint
        new_fm = np.delete(dp.feature_matrix, idx, axis=1) if dp.feature_matrix.size else dp.feature_matrix
        out.append(RankingDataPoint(
            episode_seed=dp.episode_seed,
            candidates=dp.candidates,
            feature_matrix=new_fm,
            y_labels=dp.y_labels,
            true_root=dp.true_root,
            no_action_loss=dp.no_action_loss,
        ))
    return out


def main(
    archetypes: list[str],
    n_train_episodes: int,
    n_test_episodes: int,
    seeds: list[int],
    ablation: bool,
    out_dir: str,
) -> None:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(out_dir)
    tee = _Tee(out_root / "logs" / f"run_ranker_{stamp}.log")

    try:
        print(f"run timestamp: {stamp}")
        print(f"archetypes: {archetypes}   train={n_train_episodes}  test={n_test_episodes}  seeds={seeds}")
        print(f"ablation: {ablation}\n")

        rows_main, rows_ablation = [], []

        for seed in seeds:
            print(f"\n############### seed = {seed} ###############")
            for arch_name in archetypes:
                cfg = ARCHETYPES[arch_name]
                dag = cfg["build"]()
                cal = cfg["cal"](dag)
                templates = load_disruption_library(cfg["disruption_yaml"])
                target_node = SERVICE_RISK_NODE[arch_name]
                print(f"=== {arch_name}  seed={seed}  target={target_node}  ancestors={len(dag.ancestors(target_node))} ===")

                print(f"[{arch_name}/{seed}] building train set ({n_train_episodes} episodes) ...", flush=True)
                train_set = build_ranking_dataset(
                    dag=dag, cal=cal, templates=templates, loss_class=cfg["loss_cls"],
                    loss_horizon=cfg["horizon"], n_episodes=n_train_episodes,
                    n_steps=cfg["n_steps"], base_seed=seed * 1000,
                    cost_scale=cfg["cost_scale"],
                )
                print(f"[{arch_name}/{seed}] building test set ({n_test_episodes} episodes) ...", flush=True)
                test_set = build_ranking_dataset(
                    dag=dag, cal=cal, templates=templates, loss_class=cfg["loss_cls"],
                    loss_horizon=cfg["horizon"], n_episodes=n_test_episodes,
                    n_steps=cfg["n_steps"], base_seed=(seed * 1000) + n_train_episodes,
                    cost_scale=cfg["cost_scale"],
                )

                print(f"[{arch_name}/{seed}] training LambdaMART ...", flush=True)
                lm = train_lambdamart(train_set, random_state=seed)

                for method_name, ranker in (
                    ("lambdamart", lm),
                    ("severity_only", _instantiate_baseline("severity_only", dag, target_node)),
                    ("true_root", _instantiate_baseline("true_root", dag, target_node).fit()),
                    ("train_selected_static", _instantiate_baseline("train_selected_static", dag, target_node).fit(train_set)),
                    ("correlation_only", _instantiate_baseline("correlation_only", dag, target_node)),
                    ("equal_weight", _instantiate_baseline("equal_weight", dag, target_node)),
                    ("human_rule", _instantiate_baseline("human_rule", dag, target_node)),
                    ("constant_buffer", _instantiate_baseline("constant_buffer", dag, target_node, arch_name)),
                ):
                    res = evaluate_ranker(ranker, test_set, arch_name, method_name)
                    print(f"  {method_name:18s}  T1={res.top1:.2f}  T3={res.top3:.2f}  T5={res.top5:.2f}  "
                          f"NDCG@5={res.ndcg5:.3f}  loss_avoided={res.loss_avoided_mean:.3f} (±{res.loss_avoided_std:.3f})")

                    raw = out_root / "raw" / f"ranker_{arch_name}_{method_name}_seed{seed}_{stamp}.json"
                    raw.parent.mkdir(parents=True, exist_ok=True)
                    raw.write_text(json.dumps({
                        "archetype": arch_name,
                        "method": method_name,
                        "seed": seed,
                        "top1": res.top1, "top3": res.top3, "top5": res.top5,
                        "ndcg5": res.ndcg5,
                        "loss_avoided_mean": res.loss_avoided_mean,
                        "loss_avoided_std": res.loss_avoided_std,
                        "per_episode": res.per_episode,
                    }, default=float))

                    rows_main.append({
                        "archetype": arch_name, "method": method_name, "seed": seed,
                        "top1": res.top1, "top3": res.top3, "top5": res.top5,
                        "ndcg5": res.ndcg5,
                        "loss_avoided_mean": res.loss_avoided_mean,
                        "loss_avoided_std": res.loss_avoided_std,
                    })

                if ablation:
                    print(f"\n[{arch_name}/{seed}] ablation: leave-one-feature-out (LambdaMART)")
                    base_res = next(r for r in rows_main
                                    if r["archetype"] == arch_name
                                    and r["method"] == "lambdamart"
                                    and r["seed"] == seed)
                    rows_ablation.append({
                        "archetype": arch_name, "seed": seed, "ablated": "(full feature set)",
                        "top3": base_res["top3"], "loss_avoided": base_res["loss_avoided_mean"],
                        "delta_top3": 0.0, "delta_loss_avoided": 0.0,
                    })
                    for feat in FEATURE_NAMES:
                        ds_train = _drop_feature(train_set, feat)
                        ds_test = _drop_feature(test_set, feat)
                        lm_abl = train_lambdamart(ds_train, random_state=seed)
                        abl_res = evaluate_ranker(lm_abl, ds_test, arch_name, "lambdamart_ablated")
                        drop_t3 = abl_res.top3 - base_res["top3"]
                        drop_la = abl_res.loss_avoided_mean - base_res["loss_avoided_mean"]
                        print(f"  -{feat:25s}  T3={abl_res.top3:.2f} ({drop_t3:+.2f})  "
                              f"loss_avoided={abl_res.loss_avoided_mean:.3f} ({drop_la:+.3f})")
                        rows_ablation.append({
                            "archetype": arch_name, "seed": seed, "ablated": feat,
                            "top3": abl_res.top3, "loss_avoided": abl_res.loss_avoided_mean,
                            "delta_top3": drop_t3, "delta_loss_avoided": drop_la,
                        })

        if rows_main:
            tv = out_root / "tables" / "table_v_ranking.csv"
            tv.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows_main).to_csv(tv, index=False)
            print(f"\n[done] Table V -> {tv}")
        if rows_ablation:
            tvi = out_root / "tables" / "table_vi_ablation.csv"
            pd.DataFrame(rows_ablation).to_csv(tvi, index=False)
            print(f"[done] Table VI -> {tvi}")
    finally:
        tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archetypes", nargs="+", default=["DI", "SE", "CM"])
    parser.add_argument("--n-train-episodes", type=int, default=200)
    parser.add_argument("--n-test-episodes", type=int, default=200)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--ablation", action="store_true", default=True)
    parser.add_argument("--no-ablation", dest="ablation", action="store_false")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()
    main(args.archetypes, args.n_train_episodes, args.n_test_episodes, args.seeds, args.ablation, args.out_dir)
