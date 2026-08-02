"""§7.6 / §8.8 cross-archetype schema transfer.

Trains LambdaMART on a source archetype, applies inverse-CDF feature alignment
+ lag rescaling + Y rescaling to a target archetype, and evaluates the frozen
source-trained ranker on the transformed target.

Saves:
    outputs/logs/run_transfer_<stamp>.log
    outputs/tables/table_viii_transfer.csv
    outputs/raw/transfer_<src>_to_<tgt>_<stamp>.json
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
from dacri.ranking import FEATURE_NAMES
from dacri.ranking.harness import (
    RankingDataPoint,
    build_ranking_dataset,
    evaluate_ranker,
    train_lambdamart,
)
from dacri.transfer import SchemaTransfer


ARCHETYPES = {
    "DI": {"build": build_di, "cal": di_cal, "loss_cls": DILoss,
           "disruption_yaml": "configs/disruptions_di.yaml", "horizon": 30, "n_steps": 120},
    "SE": {"build": build_se, "cal": se_cal, "loss_cls": SELoss,
           "disruption_yaml": "configs/disruptions_se.yaml", "horizon": 21, "n_steps": 120},
    "CM": {"build": build_cm, "cal": cm_cal, "loss_cls": CMLoss,
           "disruption_yaml": "configs/disruptions_cm.yaml", "horizon": 26, "n_steps": 156},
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


def _build_archetype_data(arch_name: str, n_train: int, n_test: int, seed: int):
    cfg = ARCHETYPES[arch_name]
    dag = cfg["build"]()
    cal = cfg["cal"](dag)
    templates = load_disruption_library(cfg["disruption_yaml"])
    train = build_ranking_dataset(
        dag=dag, cal=cal, templates=templates, loss_class=cfg["loss_cls"],
        loss_horizon=cfg["horizon"], n_episodes=n_train,
        n_steps=cfg["n_steps"], base_seed=seed * 1000,
    )
    test = build_ranking_dataset(
        dag=dag, cal=cal, templates=templates, loss_class=cfg["loss_cls"],
        loss_horizon=cfg["horizon"], n_episodes=n_test,
        n_steps=cfg["n_steps"], base_seed=seed * 1000 + 500,
    )
    return train, test


def _fit_schema_transfer(source_train: list[RankingDataPoint]) -> SchemaTransfer:
    fm = np.concatenate([dp.feature_matrix for dp in source_train if dp.feature_matrix.size], axis=0)
    y = np.concatenate([dp.y_labels for dp in source_train if dp.y_labels.size], axis=0)
    lags = fm[:, FEATURE_NAMES.index("edge_lag")]
    df = pd.DataFrame(fm, columns=FEATURE_NAMES)
    st = SchemaTransfer(feature_classes={"all": list(FEATURE_NAMES)})
    st.fit_source(df, source_y=y, source_lags=lags)
    return st


def _transform_test_set(test: list[RankingDataPoint], st: SchemaTransfer) -> list[RankingDataPoint]:
    target_lags = np.concatenate([dp.feature_matrix[:, FEATURE_NAMES.index("edge_lag")]
                                  for dp in test if dp.feature_matrix.size])
    target_median = float(np.median(target_lags)) if target_lags.size else 1.0
    out: list[RankingDataPoint] = []
    for dp in test:
        if dp.feature_matrix.size == 0:
            out.append(dp); continue
        df = pd.DataFrame(dp.feature_matrix, columns=FEATURE_NAMES)
        df_t = st.transform_target_features(df)
        # rescale the edge_lag column
        rescaled_lags = st.rescale_lags(df_t["edge_lag"].to_numpy(), target_median)
        df_t["edge_lag"] = rescaled_lags
        out.append(RankingDataPoint(
            episode_seed=dp.episode_seed,
            candidates=dp.candidates,
            feature_matrix=df_t.to_numpy(),
            y_labels=dp.y_labels,  # we evaluate against TARGET's own Y (in-domain truth)
            true_root=dp.true_root,
            no_action_loss=dp.no_action_loss,
        ))
    return out


def main(directions, n_train, n_test, seeds, out_dir):
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(out_dir)
    tee = _Tee(out_root / "logs" / f"run_transfer_{stamp}.log")
    try:
        print(f"run timestamp: {stamp}")
        print(f"transfer directions: {directions}")
        print(f"train={n_train}  test={n_test}  seeds={seeds}\n")

        rows = []
        for seed in seeds:
            print(f"\n############### seed = {seed} ###############")
            cache: dict[str, tuple] = {}

            for (src, tgt) in directions:
                print(f"\n=== TRANSFER  {src} → {tgt}  (seed={seed}) ===")
                if src not in cache:
                    print(f"  building {src} (source)  ...", flush=True)
                    cache[src] = _build_archetype_data(src, n_train, n_test, seed)
                if tgt not in cache:
                    print(f"  building {tgt} (target)  ...", flush=True)
                    cache[tgt] = _build_archetype_data(tgt, n_train, n_test, seed)

                src_train, src_test = cache[src]
                tgt_train, tgt_test = cache[tgt]

                print(f"  training LambdaMART on {src} ...", flush=True)
                lm_source = train_lambdamart(src_train, random_state=seed)
                print(f"  training in-domain LambdaMART on {tgt} ...", flush=True)
                lm_target = train_lambdamart(tgt_train, random_state=seed)

                print(f"  fitting SchemaTransfer on {src} feature/Y distributions ...", flush=True)
                st = _fit_schema_transfer(src_train)
                transformed_tgt_test = _transform_test_set(tgt_test, st)

                in_domain = evaluate_ranker(lm_target, tgt_test, tgt, "lambdamart_indomain")
                transferred = evaluate_ranker(lm_source, transformed_tgt_test, tgt, f"lambdamart_{src}_to_{tgt}")

                print(f"  IN-DOMAIN {tgt:3s}: T1={in_domain.top1:.2f} T3={in_domain.top3:.2f} "
                      f"NDCG@5={in_domain.ndcg5:.3f} loss_avoided={in_domain.loss_avoided_mean:.3f}")
                print(f"  TRANSFER {src}→{tgt}: T1={transferred.top1:.2f} T3={transferred.top3:.2f} "
                      f"NDCG@5={transferred.ndcg5:.3f} loss_avoided={transferred.loss_avoided_mean:.3f}")
                retention_t3 = (transferred.top3 / in_domain.top3) if in_domain.top3 > 0 else float("nan")
                retention_la = (transferred.loss_avoided_mean / in_domain.loss_avoided_mean) if in_domain.loss_avoided_mean else float("nan")

                raw = out_root / "raw" / f"transfer_{src}_to_{tgt}_seed{seed}_{stamp}.json"
                raw.parent.mkdir(parents=True, exist_ok=True)
                raw.write_text(json.dumps({
                    "source": src, "target": tgt, "seed": seed,
                    "in_domain": {"top1": in_domain.top1, "top3": in_domain.top3, "top5": in_domain.top5,
                                  "ndcg5": in_domain.ndcg5, "loss_avoided_mean": in_domain.loss_avoided_mean},
                    "transferred": {"top1": transferred.top1, "top3": transferred.top3, "top5": transferred.top5,
                                    "ndcg5": transferred.ndcg5, "loss_avoided_mean": transferred.loss_avoided_mean},
                    "retention": {"top3": retention_t3, "loss_avoided": retention_la},
                }, default=float))

                rows.append({
                    "source": src, "target": tgt, "seed": seed,
                    "in_domain_top3": in_domain.top3, "in_domain_ndcg5": in_domain.ndcg5,
                    "in_domain_loss_avoided": in_domain.loss_avoided_mean,
                    "transferred_top3": transferred.top3, "transferred_ndcg5": transferred.ndcg5,
                    "transferred_loss_avoided": transferred.loss_avoided_mean,
                    "retention_top3": retention_t3, "retention_loss_avoided": retention_la,
                })

        if rows:
            tbl = out_root / "tables" / "table_viii_transfer.csv"
            tbl.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(tbl, index=False)
            print(f"\n[done] Table VIII -> {tbl}")
    finally:
        tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directions", nargs="+",
                        default=["DI->SE", "DI->CM"],
                        help="space-separated list of 'SRC->TGT' pairs")
    parser.add_argument("--n-train", type=int, default=60)
    parser.add_argument("--n-test", type=int, default=30)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()
    parsed = [tuple(d.split("->")) for d in args.directions]
    main(parsed, args.n_train, args.n_test, args.seeds, args.out_dir)
