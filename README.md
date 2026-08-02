# DACRI / CriticalSCM-Bench v1 — ICECCME 2026 artifact

Companion code and evidence for:

> **DACRI: Decision-Aware Causal Intervention Ranking for Critical Supply Chains**
> Shiqi Huang\*, Jiani He\*, Dingyan Shang\*, Yihua Xu, Jize Li, Yan Lyu,
> Lashimi Muraleedharan Nair (\*equal contribution)
> Proc. ICECCME 2026, 15–17 October 2026, Bali, Indonesia

This repository *is* Supplementary Artifact A as cited in §VI-N and §VII of the
paper. It contains the benchmark, the evaluation harness, every driver script,
and the stored outputs behind every reported number. It adds no evidence beyond
what the paper reports. The manuscript itself is not redistributed here; it is
available from IEEE Xplore. Section and table labels used below are the paper's.

For the exact command that regenerates each table, see
[`dacri/REPRODUCE.md`](dacri/REPRODUCE.md). Several drivers need flags that
differ from their argparse defaults, so run the commands listed there rather
than the bare driver.

## Where each claim comes from

Every stored file lives in `dacri/outputs/tables/`.

| Paper element | Driver | Stored output |
|---|---|---|
| Table II ranking rows | `run_5seed_formal.py` | `table_v_ranking_summary.csv` |
| Table II perfect-value oracle row | `research_scripts/15_decision_value_ceiling.py` | `table_x_decision_value_ceiling.csv` |
| Table III detection | `scripts/02_run_detectors.py` | `table_i_leadtime.csv` |
| Table IV intervention sensitivity | `research_scripts/16_intervention_sensitivity.py` | `table_x_intervention_sensitivity.csv` |
| Table V guarded explanation | `research_scripts/20_guarded_explanation_study.py` | `table_x_guarded_explanation_summary.csv` |
| §VI-A paired significance | `run_sweep_sig.py` | `table_x_cost_sweep_significance.json` |
| §VI-B graph swap, no-graph net value | `run_bdf.py` | `table_x_graph_ablation_transfer.json` (`downstream`) |
| §VI-B edge recall at `pc_alpha=0.01` | `run_discovery_alpha01.py` | `table_x_discovery_recall_alpha01.csv` |
| §VI-C learning curve | `research_scripts/17_learning_curve.py` | `table_x_learning_curve.csv` |
| §VI-D feature ablation | `run_bdf.py` | `table_x_graph_ablation_transfer.json` (`ablation`) |
| §VI-E cost-scale sweep | `run_sweep_sig.py` | `table_x_cost_sweep_significance.json` |
| §VI-F feasibility specifications | `research_scripts/13_feasibility_sensitivity.py` | `table_x_feasibility_sensitivity.csv` |
| §VI-F floor saturation | `research_scripts/23_benchmark_scale_audit.py` | `table_x_feasibility_saturation.csv`, `table_x_scale_audit_summary.json` |
| §VI-F forced action and abstention | `research_scripts/27_no_action_faithful.py` | `table_x_no_action_faithful.csv` + summary |
| §VI-F stochastic response | `research_scripts/26_stochastic_intervention.py` | `table_x_stochastic_intervention.csv` + summary |
| §VI-G circular-evaluation control | `research_scripts/24_circular_eval_frozen_ranker.py` | `table_x_circular_eval_frozen.csv` + summary |
| §VI-H held-out disruptions | `research_scripts/14_ood_holdout.py` | `table_x_ood_holdout.csv` |
| §VI-I schema transfer | `run_bdf.py` | `table_x_graph_ablation_transfer.json` (`transfer`) |
| §VI-J lag-scale test | `research_scripts/25_lag_mismatch.py` | `table_x_lag_mismatch_summary.json` (raw: `table_x_lag_mismatch.csv`) |
| §VI-K Backblaze check | `research_scripts/05_backblaze_sanity.py` | `table_ix_backblaze.csv`, `dacri/outputs/logs/backblaze_sanity_20260518_230050.log` |
| §VI-L detection timing | `run_offset_sens.py` | `table_x_detection_offset_sensitivity.json` |
| §VI-M walkthrough | `research_scripts/19_find_walkthrough.py` | `table_x_walkthrough.csv` |
| §VI-N guarded study record | `research_scripts/20_guarded_explanation_study.py` | `table_x_guarded_*` |

Table I is a schema definition and has no data file. The paper has no figures.

Reproducing a number from these files needs the aggregation its driver used.
Table II and Table III are per-seed values then the median across seeds, and the
percentages in the text use the unrounded seed-level summaries. §VI-H is the mean
across seeds within each held-out template, then the mean across templates — a
plain median over all rows does not reproduce the reported retention. §VI-B recall
is the median over seeds 0–4; read the `seed = median` rows of
`table_x_discovery_recall_alpha01.csv`, not `table_iii_graph_recovery.csv`, which
is the `pc_alpha = 0.05` run and reports different PCMCI values.

These files are per-seed raw output or come from a different regime or an earlier
table numbering, so their values are **not** expected to equal the paper's:
`table_ii_detection_quality.csv`, `table_iii_graph_recovery.csv`,
`table_iv_downstream_utility.csv`, `table_v_ranking.csv`, `table_vi_ablation.csv`,
`table_viii_transfer.csv`, `table_x_operating_point_audit.csv`. Their file-name
numerals follow an earlier draft's numbering and do not correspond to Tables I–V.

## Guarded explanation study

Packet schema `dacri/dacri/explanation/packet.py`; study design, prompt text and
versions, response schema and fixed no-action rule
`dacri/scripts/research_scripts/20_guarded_explanation_study.py`; API client and
recorded model identifier `dacri/dacri/explanation/llm.py`; validator and fallback
rules `dacri/dacri/explanation/guard.py`.

The recorded study uses API identifier `deepseek-v4-flash`, 90 packets (30 per
archetype, 11 of them no-action), three generations per packet and two model
prompting conditions, for 540 API calls. Template and guarded rows are
deterministic derived conditions and add no API calls. The language model renders
a decision fixed upstream; it does not select or modify the intervention. No human
audit was completed, so these artifacts do not support claims about usefulness,
style, human factors, or complete semantic faithfulness.

The recorded prompt version is `guarded-v1-124f816`, generated at commit
`124f816853497b76a222cfa03e23d4c09592e61f` of the development repository. This
artifact is published without that history, so the prompts are verified against
the SHA-256 hashes in `table_x_guarded_prompt_provenance.json`;
`verify_submission_artifacts.py` performs that check and reports it as a
hash-only verification.

An earlier retention-gate explanation study and its outputs are not part of this
artifact; the guarded study in §VI-N supersedes it.

## Verify without running experiments (about 5 seconds)

One script cross-checks the stored outputs against the summaries quoted in the
paper. It fails loudly rather than accepting a mismatch.

```bash
python3 verify_submission_artifacts.py
```

This confirms the feasibility, stochastic-response and circular-control ranges
against `dacri/outputs/tables/`, the guarded-study record (90 packets, 540 API
generations, 1,080 rows), and the recorded prompt hashes. Checks that need files
this artifact does not ship — the manuscript source, the compiled PDF, and the
development history — report `SKIP` with the reason rather than failing.

## Reproduce the experiments

```bash
cd dacri
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=. PYTHONHASHSEED=0

python run_5seed_formal.py      # Table II  decision-aware ranking
python run_sweep_sig.py         # §VI-A significance, §VI-E cost sweep
python run_bdf.py               # §VI-B graph swap, §VI-D ablation, §VI-I transfer
python run_discovery_alpha01.py # §VI-B edge recall at pc_alpha=0.01
python run_offset_sens.py       # §VI-L detection timing
python scripts/02_run_detectors.py --archetypes DI SE CM \
  --detectors ewma_mad isolation_forest lstm_ae usad mtad_gat \
  --n-episodes 200 --seeds 0 1 2 3 4 --far 1.0     # Table III
```

Two things are easy to get wrong. Several research drivers need flags that differ
from their argparse defaults (for example `16_intervention_sensitivity.py` needs
`--n-train 150 --n-test 150`, and `24_circular_eval_frozen_ranker.py` needs
`--seeds 0 1 2 3 4`). And `PYTHONHASHSEED=0` is required, because
`dacri/dacri/ranking/harness.py` seeds the stochastic-response RNG from
`hash(candidate_name)` and CPython randomizes string hashing per process.
[`dacri/REPRODUCE.md`](dacri/REPRODUCE.md) gives the exact command for every
table; run those rather than the bare driver.

Reproduced values are expected to agree with the stored tables to the printed
precision, not bit-for-bit. Floating-point reductions in NumPy and LightGBM
depend on the BLAS build and thread count, so last-place digits can differ
between machines; where a rank is a near-tie, that can move an NDCG figure by
about 0.002. No value quoted in the paper is sensitive at that scale.

Secondary studies live in `dacri/scripts/research_scripts/`; see
[`dacri/REPRODUCE.md`](dacri/REPRODUCE.md) for the full mapping. The guarded
explanation study (`20_guarded_explanation_study.py`) needs `DEEPSEEK_API_KEY`
in the environment; its complete recorded output is committed, so no API call is
required to check any reported number.

## Layout

```
verify_submission_artifacts.py   cross-checks stored outputs against the paper
dacri/     benchmark, evaluation harness, drivers, configs, stored outputs, tests
  configs/          archetype DAGs (DI 12 nodes, SE 10, CM 9) and calibration
  dacri/            library: bench, ranking, detectors, discovery, explanation, eval
  scripts/          numbered experiment drivers
  outputs/tables/   every table and summary cited by the paper
  outputs/raw/      per-episode raw run outputs
```

## Scope and limits

CriticalSCM-Bench v1 is a controlled synthetic benchmark with causal ground
truth. Public datasets (Backblaze, UCI SECOM, USGS) calibrate input-node
marginals only; graphs, counterfactual labels, and intervention costs are
synthetic. The Backblaze check in §VI-K exercises the detection layer only.
The guarded explanation study reports automatic checks with no completed human
audit. The paper states these limits in §V, §VI-F, §VI-N, and §VII.

## Citing this artifact

The paper cites this repository at
`https://github.com/dyshang/dacri-criticalscm-bench`. The submitted state is
frozen under the tag `iceccme2026-camera-ready`; cite that tag to pin the exact
contents:
`https://github.com/dyshang/dacri-criticalscm-bench/tree/iceccme2026-camera-ready`.
GitHub serves a downloadable archive of that exact tag at
`https://github.com/dyshang/dacri-criticalscm-bench/archive/refs/tags/iceccme2026-camera-ready.zip`
for any venue that requires a file rather than a link.

## License

The [MIT license](LICENSE) covers everything in this repository: the code, the
configurations, and the stored experiment outputs.
