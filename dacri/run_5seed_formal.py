"""Formal 5-seed x 200-episode ranking experiment with intervention cost.

Archetype-specific benchmark settings: DI/SE cost_scale = 0.3 and CM = 0.1.
The values are design parameters rather than empirically calibrated costs.

Outputs per-seed and aggregated (median + IQR) net value, NDCG@5, and
degeneracy (buffer-argmax fraction) for LambdaMART, constant-buffer,
severity-only, correlation-only, equal-weight, human-rule.
"""
import json
import sys
import csv
import warnings
import numpy as np
from pathlib import Path
from collections import Counter

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRanker was fitted with feature names",
)

from dacri.archetypes import build_di, build_se, build_cm
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.calibration import load_disruption_library
from dacri.losses import DILoss, SELoss, CMLoss
from dacri.ranking import (
    SeverityOnlyRanker, ConstantBufferRanker, CorrelationOnlyRanker,
    EqualWeightRanker, HumanRuleRanker, TrainSelectedStaticRanker,
    TrueRootRanker,
)
from dacri.ranking.candidates import SERVICE_RISK_NODE
from dacri.ranking.harness import build_ranking_dataset, evaluate_ranker, train_lambdamart

BUFFER = {'DI': 'spare_buffer_level', 'SE': 'component_inventory', 'CM': 'stockpile_buffer'}
CONFIGS = {
    'DI': dict(build=build_di, cal=di_cal, loss=DILoss, yaml='configs/disruptions_di.yaml',
               horizon=30, n_steps=120, cost_scale=0.3),
    'SE': dict(build=build_se, cal=se_cal, loss=SELoss, yaml='configs/disruptions_se.yaml',
               horizon=21, n_steps=120, cost_scale=0.3),
    'CM': dict(build=build_cm, cal=cm_cal, loss=CMLoss, yaml='configs/disruptions_cm.yaml',
               horizon=26, n_steps=156, cost_scale=0.1),
}
SEEDS = [0, 1, 2, 3, 4]
N_TRAIN = 200
N_TEST = 200

results = {a: {} for a in CONFIGS}

for arch, cfg in CONFIGS.items():
    dag = cfg['build']()
    cal = cfg['cal'](dag)
    templates = load_disruption_library(cfg['yaml'])
    target = SERVICE_RISK_NODE[arch]
    cs = cfg['cost_scale']

    per_seed = {m: {'net': [], 'ndcg': []} for m in
                ['lambdamart', 'constant_buffer', 'severity_only',
                 'train_selected_static', 'true_root',
                 'correlation_only', 'equal_weight', 'human_rule']}
    buf_argmax_fracs = []

    for seed in SEEDS:
        print(f'[{arch}] seed={seed} cost_scale={cs} building train/test...', flush=True)
        # disjoint seeds: train base = seed*1000, test base = seed*1000 + N_TRAIN
        train = build_ranking_dataset(dag=dag, cal=cal, templates=templates,
            loss_class=cfg['loss'], loss_horizon=cfg['horizon'], n_episodes=N_TRAIN,
            n_steps=cfg['n_steps'], base_seed=seed*1000, cost_scale=cs)
        test = build_ranking_dataset(dag=dag, cal=cal, templates=templates,
            loss_class=cfg['loss'], loss_horizon=cfg['horizon'], n_episodes=N_TEST,
            n_steps=cfg['n_steps'], base_seed=seed*1000 + N_TRAIN, cost_scale=cs)

        # degeneracy
        argmax_nodes = [dp.candidates[np.argmax(dp.y_labels)] for dp in test]
        buf_argmax_fracs.append(sum(1 for n in argmax_nodes if n == BUFFER[arch]) / len(test))

        lm = train_lambdamart(train, random_state=seed)
        rankers = {
            'lambdamart': lm,
            'constant_buffer': ConstantBufferRanker(buffer_node=BUFFER[arch]).fit(),
            'severity_only': SeverityOnlyRanker(),
            'train_selected_static': TrainSelectedStaticRanker().fit(train),
            'true_root': TrueRootRanker().fit(),
            'correlation_only': CorrelationOnlyRanker(),
            'equal_weight': EqualWeightRanker(),
            'human_rule': HumanRuleRanker(dag=dag, target_node=target).fit(),
        }
        for mname, r in rankers.items():
            res = evaluate_ranker(r, test, arch, mname)
            per_seed[mname]['net'].append(res.loss_avoided_mean)
            per_seed[mname]['ndcg'].append(res.ndcg5)

    # aggregate: median + IQR across seeds
    agg = {}
    for mname, d in per_seed.items():
        net = np.array(d['net']); ndcg = np.array(d['ndcg'])
        agg[mname] = {
            'net_median': float(np.median(net)),
            'net_iqr': [float(np.quantile(net, 0.25)), float(np.quantile(net, 0.75))],
            'net_per_seed': [float(x) for x in net],
            'ndcg_median': float(np.median(ndcg)),
            'ndcg_iqr': [float(np.quantile(ndcg, 0.25)), float(np.quantile(ndcg, 0.75))],
        }
    results[arch] = {
        'cost_scale': cs,
        'buffer_argmax_frac_median': float(np.median(buf_argmax_fracs)),
        'buffer_argmax_per_seed': [float(x) for x in buf_argmax_fracs],
        'methods': agg,
    }
    print(f'\n===== {arch} (cost_scale={cs}) =====')
    print(f'  buffer-argmax median: {results[arch]["buffer_argmax_frac_median"]*100:.0f}%')
    for mname, a in agg.items():
        print(f'  {mname:18s} net={a["net_median"]:.4f} [{a["net_iqr"][0]:.4f},{a["net_iqr"][1]:.4f}]  ndcg={a["ndcg_median"]:.3f}')

with open('/tmp/dacri_5seed_results.json', 'w') as f:
    json.dump(results, f, indent=2)

out_dir = Path('outputs/tables')
out_dir.mkdir(parents=True, exist_ok=True)
summary_rows = []
for arch, arch_results in results.items():
    for method, values in arch_results['methods'].items():
        summary_rows.append({
            'archetype': arch,
            'method': method,
            'cost_scale': arch_results['cost_scale'],
            'buffer_argmax_frac_median': arch_results['buffer_argmax_frac_median'],
            'net_median': values['net_median'],
            'net_iqr_low': values['net_iqr'][0],
            'net_iqr_high': values['net_iqr'][1],
            'ndcg5_median': values['ndcg_median'],
            'ndcg5_iqr_low': values['ndcg_iqr'][0],
            'ndcg5_iqr_high': values['ndcg_iqr'][1],
        })
with (out_dir / 'table_v_ranking_summary.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
    writer.writeheader()
    writer.writerows(summary_rows)

print('\n[done] -> /tmp/dacri_5seed_results.json')
print('[done] -> outputs/tables/table_v_ranking_summary.csv')
