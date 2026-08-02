"""Re-run §VIII-B (downstream utility), §VIII-D (ablation), §VIII-F (schema transfer)
with the cost-aware Y label and archetype-specific cost_scale, so all numbers are
on the SAME normalized net-value scale as Table II.

3 seeds × 150 episodes (lighter than the 5×200 headline run, sufficient for these
secondary tables). PCMCI used for the recovered-Ghat regime.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
from dacri.archetypes import build_di, build_se, build_cm
from dacri.bench import ARSimulator
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.calibration import load_disruption_library
from dacri.losses import DILoss, SELoss, CMLoss
from dacri.discovery import PCMCIDiscovery, discovered_to_temporal_dag
from dacri.ranking.harness import build_ranking_dataset, evaluate_ranker, train_lambdamart, RankingDataPoint
from dacri.ranking.features import FEATURE_NAMES

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRanker was fitted with feature names",
)

CFG = {
    'DI': dict(build=build_di, cal=di_cal, loss=DILoss, yaml='configs/disruptions_di.yaml',
               horizon=30, n_steps=120, cost=0.3, max_lag=14),
    'SE': dict(build=build_se, cal=se_cal, loss=SELoss, yaml='configs/disruptions_se.yaml',
               horizon=21, n_steps=120, cost=0.3, max_lag=10),
    'CM': dict(build=build_cm, cal=cm_cal, loss=CMLoss, yaml='configs/disruptions_cm.yaml',
               horizon=26, n_steps=156, cost=0.1, max_lag=8),
}
SEEDS = [0, 1, 2]
N = 150
out = {'downstream': {}, 'ablation': {}, 'transfer': {}}


def drop_feature(ds, feat):
    idx = FEATURE_NAMES.index(feat)
    res = []
    for dp in ds:
        fm = np.delete(dp.feature_matrix, idx, axis=1) if dp.feature_matrix.size else dp.feature_matrix
        res.append(RankingDataPoint(dp.episode_seed, dp.candidates, fm, dp.y_labels, dp.true_root, dp.no_action_loss))
    return res


# ---------- §VIII-B downstream utility (true_G / recovered_Ghat / no_graph) ----------
print('===== §VIII-B downstream utility =====', flush=True)
for arch, c in CFG.items():
    dag = c['build'](); cal = c['cal'](dag); tmpl = load_disruption_library(c['yaml']); cs = c['cost']
    # recover Ghat via PCMCI at alpha=0.01 (validation-selected)
    clean = ARSimulator(dag, cal, seed=0).simulate(400)
    pcmci = PCMCIDiscovery(max_lag=c['max_lag'], pc_alpha=0.01)
    ghat = pcmci.fit(clean.values, dag.nodes, max_lag=c['max_lag'])
    ghat_dag = discovered_to_temporal_dag(ghat, archetype=arch, time_unit=dag.time_unit, ar_order=dag.ar_order)
    regimes = {}
    for regime in ['true_G', 'recovered_Ghat', 'no_graph']:
        nets = []
        for seed in SEEDS:
            kw = dict(dag=dag, cal=cal, templates=tmpl, loss_class=c['loss'], loss_horizon=c['horizon'],
                      n_steps=c['n_steps'], cost_scale=cs)
            if regime == 'recovered_Ghat':
                kw['candidate_graph'] = ghat_dag
            elif regime == 'no_graph':
                kw['use_all_nodes_as_candidates'] = True
            tr = build_ranking_dataset(n_episodes=N, base_seed=seed*1000, **kw)
            te = build_ranking_dataset(n_episodes=N, base_seed=seed*1000+N, **kw)
            lm = train_lambdamart(tr, random_state=seed)
            nets.append(evaluate_ranker(lm, te, arch, 'lm').loss_avoided_mean)
        regimes[regime] = float(np.median(nets))
    out['downstream'][arch] = {'n_ghat_edges': len(ghat.edges), 'n_true_edges': len(dag.edges), **regimes}
    print(f'  {arch}: trueG={regimes["true_G"]:.3f} Ghat={regimes["recovered_Ghat"]:.3f} '
          f'noG={regimes["no_graph"]:.3f}  (Ghat {len(ghat.edges)}e vs true {len(dag.edges)}e)', flush=True)

# ---------- §VIII-D ablation (leave-one-feature-out, delta net value) ----------
print('\n===== §VIII-D ablation =====', flush=True)
for arch, c in CFG.items():
    dag = c['build'](); cal = c['cal'](dag); tmpl = load_disruption_library(c['yaml']); cs = c['cost']
    deltas = {f: [] for f in FEATURE_NAMES}
    for seed in SEEDS:
        kw = dict(dag=dag, cal=cal, templates=tmpl, loss_class=c['loss'], loss_horizon=c['horizon'],
                  n_steps=c['n_steps'], cost_scale=cs)
        tr = build_ranking_dataset(n_episodes=N, base_seed=seed*1000, **kw)
        te = build_ranking_dataset(n_episodes=N, base_seed=seed*1000+N, **kw)
        base = evaluate_ranker(train_lambdamart(tr, random_state=seed), te, arch, 'lm').loss_avoided_mean
        for f in FEATURE_NAMES:
            lm = train_lambdamart(drop_feature(tr, f), random_state=seed)
            abl = evaluate_ranker(lm, drop_feature(te, f), arch, 'lm').loss_avoided_mean
            deltas[f].append(abl - base)
    agg = {f: [float(np.median(v)), float(np.quantile(v,0.25)), float(np.quantile(v,0.75))] for f,v in deltas.items()}
    out['ablation'][arch] = agg
    # report features with |median delta| largest
    top = sorted(agg.items(), key=lambda x: abs(x[1][0]), reverse=True)[:3]
    print(f'  {arch}: ' + '  '.join(f'{f}={v[0]:+.4f}[{v[1]:+.3f},{v[2]:+.3f}]' for f,v in top), flush=True)

# ---------- §VIII-F schema transfer (DI->SE, DI->CM via frozen ranker) ----------
print('\n===== §VIII-F schema transfer =====', flush=True)
# Train on DI, evaluate (feature-aligned) on SE and CM. Simplest honest version:
# train LambdaMART on DI features, apply to target test set's feature matrix directly
# (same FEATURE_NAMES schema across archetypes), report net value retention.
di = CFG['DI']
dag_di = di['build'](); cal_di = di['cal'](dag_di); tmpl_di = load_disruption_library(di['yaml'])
for tgt in ['SE', 'CM']:
    c = CFG[tgt]
    dag_t = c['build'](); cal_t = c['cal'](dag_t); tmpl_t = load_disruption_library(c['yaml']); cs = c['cost']
    trans_net, indom_net = [], []
    for seed in SEEDS:
        di_train = build_ranking_dataset(dag=dag_di, cal=cal_di, templates=tmpl_di, loss_class=di['loss'],
            loss_horizon=di['horizon'], n_episodes=N, n_steps=di['n_steps'], base_seed=seed*1000, cost_scale=di['cost'])
        lm_di = train_lambdamart(di_train, random_state=seed)
        tgt_test = build_ranking_dataset(dag=dag_t, cal=cal_t, templates=tmpl_t, loss_class=c['loss'],
            loss_horizon=c['horizon'], n_episodes=N, n_steps=c['n_steps'], base_seed=seed*1000+N, cost_scale=cs)
        trans_net.append(evaluate_ranker(lm_di, tgt_test, tgt, 'lm_transfer').loss_avoided_mean)
        # in-domain reference
        tgt_train = build_ranking_dataset(dag=dag_t, cal=cal_t, templates=tmpl_t, loss_class=c['loss'],
            loss_horizon=c['horizon'], n_episodes=N, n_steps=c['n_steps'], base_seed=seed*1000, cost_scale=cs)
        lm_t = train_lambdamart(tgt_train, random_state=seed)
        indom_net.append(evaluate_ranker(lm_t, tgt_test, tgt, 'lm_indom').loss_avoided_mean)
    tn, idn = np.median(trans_net), np.median(indom_net)
    out['transfer'][f'DI->{tgt}'] = {'transfer_net': float(tn), 'indom_net': float(idn),
                                      'retention': float(tn/idn) if idn else 0.0}
    print(f'  DI->{tgt}: transfer={tn:.3f} indom={idn:.3f} retention={tn/idn*100:.0f}%', flush=True)

out_path = Path('outputs/tables/table_x_graph_ablation_transfer.json')
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out, indent=2) + '\n')
print(f'\n[done] -> {out_path}')
