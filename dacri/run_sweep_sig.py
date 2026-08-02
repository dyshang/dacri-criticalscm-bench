"""(1) cost_scale sensitivity sweep + (2) paired bootstrap significance test.

Sweep: for cost_scale in {0.1,0.2,0.3,0.5}, measure LambdaMART vs constant-buffer
net value and buffer-argmax degeneracy on each archetype (3 seeds x 150).
Goal: measure where LM does or does not beat the structural buffer baseline.

Significance: for the headline 5-seed config (DI/SE/CM at their paper cost_scale),
collect per-episode net value paired by episode. Report a paired-bootstrap
confidence interval and a paired sign-flip randomization p-value.
"""
import json
import numpy as np
import warnings
from pathlib import Path
from dacri.archetypes import build_di, build_se, build_cm
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.calibration import load_disruption_library
from dacri.losses import DILoss, SELoss, CMLoss
from dacri.ranking import ConstantBufferRanker, TrainSelectedStaticRanker
from dacri.ranking.harness import build_ranking_dataset, evaluate_ranker, train_lambdamart

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRanker was fitted with feature names",
)

BUF = {'DI':'spare_buffer_level','SE':'component_inventory','CM':'stockpile_buffer'}
CFG = {
    'DI': dict(build=build_di, cal=di_cal, loss=DILoss, yaml='configs/disruptions_di.yaml', horizon=30, n_steps=120, paper_cost=0.3),
    'SE': dict(build=build_se, cal=se_cal, loss=SELoss, yaml='configs/disruptions_se.yaml', horizon=21, n_steps=120, paper_cost=0.3),
    'CM': dict(build=build_cm, cal=cm_cal, loss=CMLoss, yaml='configs/disruptions_cm.yaml', horizon=26, n_steps=156, paper_cost=0.1),
}
out = {'sweep': {}, 'significance': {}}

# ---------- (1) SWEEP ----------
print('===== cost_scale SWEEP =====', flush=True)
SWEEP = [0.1, 0.2, 0.3, 0.5]
SEEDS_SW = [0, 1, 2]
N = 150
for arch, c in CFG.items():
    dag = c['build'](); cal = c['cal'](dag); tmpl = load_disruption_library(c['yaml'])
    out['sweep'][arch] = {}
    for cs in SWEEP:
        lm_nets, cb_nets, bufpct = [], [], []
        for seed in SEEDS_SW:
            tr = build_ranking_dataset(dag=dag, cal=cal, templates=tmpl, loss_class=c['loss'],
                loss_horizon=c['horizon'], n_episodes=N, n_steps=c['n_steps'], base_seed=seed*1000, cost_scale=cs)
            te = build_ranking_dataset(dag=dag, cal=cal, templates=tmpl, loss_class=c['loss'],
                loss_horizon=c['horizon'], n_episodes=N, n_steps=c['n_steps'], base_seed=seed*1000+N, cost_scale=cs)
            lm = train_lambdamart(tr, random_state=seed)
            lm_nets.append(evaluate_ranker(lm, te, arch, 'lm').loss_avoided_mean)
            cb_nets.append(evaluate_ranker(ConstantBufferRanker(buffer_node=BUF[arch]).fit(), te, arch, 'cb').loss_avoided_mean)
            bufpct.append(np.mean([te[i].candidates[np.argmax(te[i].y_labels)]==BUF[arch] for i in range(len(te))]))
        lm_m, cb_m = np.median(lm_nets), np.median(cb_nets)
        out['sweep'][arch][cs] = dict(lm=float(lm_m), cb=float(cb_m), buf_argmax=float(np.median(bufpct)),
                                       lm_beats_cb=bool(lm_m>=cb_m))
        print(f'  {arch} cs={cs}: LM={lm_m:.4f} CB={cb_m:.4f} {"LM>=CB" if lm_m>=cb_m else "CB>LM"}  buf%={np.median(bufpct)*100:.0f}%', flush=True)

# ---------- (2) PAIRED SIGNIFICANCE (5 seeds x 200, per-episode paired) ----------
print('\n===== PAIRED BOOTSTRAP SIGNIFICANCE (5x200) =====', flush=True)
SEEDS_SIG = [0,1,2,3,4]; NSIG = 200
rng = np.random.default_rng(12345)
for arch, c in CFG.items():
    dag = c['build'](); cal = c['cal'](dag); tmpl = load_disruption_library(c['yaml']); cs = c['paper_cost']
    contrasts = {"constant_buffer": [], "train_selected_static": []}
    for seed in SEEDS_SIG:
        tr = build_ranking_dataset(dag=dag, cal=cal, templates=tmpl, loss_class=c['loss'],
            loss_horizon=c['horizon'], n_episodes=NSIG, n_steps=c['n_steps'], base_seed=seed*1000, cost_scale=cs)
        te = build_ranking_dataset(dag=dag, cal=cal, templates=tmpl, loss_class=c['loss'],
            loss_horizon=c['horizon'], n_episodes=NSIG, n_steps=c['n_steps'], base_seed=seed*1000+NSIG, cost_scale=cs)
        lm = train_lambdamart(tr, random_state=seed)
        lm_res = evaluate_ranker(lm, te, arch, 'lm')
        references = {
            "constant_buffer": ConstantBufferRanker(buffer_node=BUF[arch]).fit(),
            "train_selected_static": TrainSelectedStaticRanker().fit(tr),
        }
        lm_pe = {p['episode_seed']: p['loss_avoided'] for p in lm_res.per_episode}
        for name, reference in references.items():
            ref_res = evaluate_ranker(reference, te, arch, name)
            ref_pe = {p['episode_seed']: p['loss_avoided'] for p in ref_res.per_episode}
            for episode_seed, lm_value in lm_pe.items():
                if episode_seed in ref_pe:
                    contrasts[name].append(lm_value - ref_pe[episode_seed])

    out['significance'][arch] = {}
    for name, values in contrasts.items():
        diffs = np.asarray(values, dtype=float)
        obs = float(np.mean(diffs))
        B = 10000
        boot = np.array([
            np.mean(rng.choice(diffs, size=len(diffs), replace=True))
            for _ in range(B)
        ])
        ci_lo, ci_hi = np.quantile(boot, [0.025, 0.975])
        null = np.array([
            np.mean(diffs * rng.choice((-1.0, 1.0), size=len(diffs)))
            for _ in range(B)
        ])
        p = float((np.sum(np.abs(null) >= abs(obs)) + 1) / (B + 1))
        out['significance'][arch][name] = dict(
            n_pairs=len(diffs),
            mean_diff=obs,
            ci=[float(ci_lo), float(ci_hi)],
            p_value=p,
            significant=bool(ci_lo > 0 or ci_hi < 0),
        )
        label = "CB" if name == "constant_buffer" else "static"
        print(
            f'  {arch} LM-{label}: n={len(diffs)} mean={obs:+.4f} '
            f'95%CI=[{ci_lo:+.4f},{ci_hi:+.4f}] p={p:.4f} '
            f'{"SIG" if (ci_lo > 0 or ci_hi < 0) else "n.s."}',
            flush=True,
        )

out_path = Path('outputs/tables/table_x_cost_sweep_significance.json')
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out, indent=2) + '\n')
print(f'\n[done] -> {out_path}')
