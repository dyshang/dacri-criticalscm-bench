"""Detection-offset sensitivity: does ranking depend on the fixed t_det offset?

Vary detection_offset over {3,5,10,14} days and measure LambdaMART net value +
NDCG@5 on each archetype (3 seeds × 150 episodes). If net value / ranking is
stable across offsets, the ranking result is robust to detection timing.
"""
import json
import numpy as np
from pathlib import Path
import warnings
from dacri.archetypes import build_di, build_se, build_cm
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.calibration import load_disruption_library
from dacri.losses import DILoss, SELoss, CMLoss
from dacri.ranking.harness import build_ranking_dataset, evaluate_ranker, train_lambdamart

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRanker was fitted with feature names",
)

CONFIGS = {
    'DI': dict(build=build_di, cal=di_cal, loss=DILoss, yaml='configs/disruptions_di.yaml',
               horizon=30, n_steps=120, cost_scale=0.3),
    'SE': dict(build=build_se, cal=se_cal, loss=SELoss, yaml='configs/disruptions_se.yaml',
               horizon=21, n_steps=120, cost_scale=0.3),
    'CM': dict(build=build_cm, cal=cm_cal, loss=CMLoss, yaml='configs/disruptions_cm.yaml',
               horizon=26, n_steps=156, cost_scale=0.1),
}
OFFSETS = [3, 5, 10, 14]
SEEDS = [0, 1, 2]
N = 150

out = {}
for arch, cfg in CONFIGS.items():
    dag = cfg['build']()
    cal = cfg['cal'](dag)
    templates = load_disruption_library(cfg['yaml'])
    cs = cfg['cost_scale']
    out[arch] = {}
    for off in OFFSETS:
        nets, ndcgs = [], []
        for seed in SEEDS:
            train = build_ranking_dataset(dag=dag, cal=cal, templates=templates,
                loss_class=cfg['loss'], loss_horizon=cfg['horizon'], n_episodes=N,
                n_steps=cfg['n_steps'], base_seed=seed*1000, cost_scale=cs,
                detection_offset=off)
            test = build_ranking_dataset(dag=dag, cal=cal, templates=templates,
                loss_class=cfg['loss'], loss_horizon=cfg['horizon'], n_episodes=N,
                n_steps=cfg['n_steps'], base_seed=seed*1000 + N, cost_scale=cs,
                detection_offset=off)
            lm = train_lambdamart(train, random_state=seed)
            res = evaluate_ranker(lm, test, arch, 'lm')
            nets.append(res.loss_avoided_mean); ndcgs.append(res.ndcg5)
        out[arch][off] = {'net': float(np.median(nets)), 'ndcg': float(np.median(ndcgs))}
        print(f'[{arch}] offset={off}d  net={np.median(nets):.4f}  ndcg={np.median(ndcgs):.3f}', flush=True)
    # stability summary
    nets = [out[arch][o]['net'] for o in OFFSETS]
    cv = float(np.std(nets) / np.mean(nets)) if np.mean(nets) else 0.0
    out[arch]['net_cv'] = cv
    print(f'===== {arch} net CV across offsets = {cv*100:.1f}% =====')

out_path = Path('outputs/tables/table_x_detection_offset_sensitivity.json')
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out, indent=2) + '\n')
print(f'[done] -> {out_path}')
