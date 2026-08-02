# DACRI / CriticalSCM-Bench — Reproduction Guide

This document maps every table and headline number in the paper to the exact
script that produces it. Section and table labels below are the paper's; the
manuscript itself is not part of this artifact. All
experiments use the cost-aware net-value objective
`Y_i = max(0, loss_avoided_i · φ_i − cost_i)` with
`cost_i = cost_scale · no_action_loss / distance(i, service_risk_node)`
(see `dacri/dacri/ranking/cost.py`).

## Setup

```bash
cd dacri
pip install -e .          # installs the dacri package + deps
```

`cost_scale` is a fixed design parameter (not tuned on test): **0.3** for the
daily-resolution archetypes (DI, SE), **0.1** for the weekly-resolution
archetype (CM).

## Table → command map

Run everything from `dacri/` with `PYTHONPATH=.` and `PYTHONHASHSEED=0`. Several
drivers take a config that is **not** their argparse default; the commands below are
the ones that reproduce the stored tables, so copy them literally.

```bash
cd dacri
export PYTHONPATH=. PYTHONHASHSEED=0
```

| Paper element | Command | Stored output |
|---|---|---|
| Table III (detection) | `python scripts/02_run_detectors.py --archetypes DI SE CM --detectors ewma_mad isolation_forest lstm_ae usad mtad_gat --n-episodes 200 --seeds 0 1 2 3 4 --far 1.0` | `table_i_leadtime.csv`, `table_ii_detection_quality.csv` |
| Table II (ranking) | `python run_5seed_formal.py` | `table_v_ranking_summary.csv` |
| §VI-A significance, §VI-E cost sweep | `python run_sweep_sig.py` | `table_x_cost_sweep_significance.json` |
| §VI-B graph swap, §VI-D ablation, §VI-I transfer | `python run_bdf.py` | `table_x_graph_ablation_transfer.json` |
| §VI-B edge recall at α=0.01 | `python run_discovery_alpha01.py` | `table_x_discovery_recall_alpha01.csv` |
| Table IV intervention sensitivity | `python scripts/research_scripts/16_intervention_sensitivity.py --n-train 150 --n-test 150` | `table_x_intervention_sensitivity.csv` |
| §VI-F feasibility sensitivity | `python scripts/research_scripts/13_feasibility_sensitivity.py --seeds 0 1 2 --n-episodes 100` | `table_x_feasibility_sensitivity.csv` |
| §VI-F scale/floor audit | `python scripts/research_scripts/23_benchmark_scale_audit.py` | `table_x_scale_audit_summary.json` |
| §VI-H OOD hold-out | `python scripts/research_scripts/14_ood_holdout.py` | `table_x_ood_holdout.csv` |
| Decision-value ceiling (Table II oracle row) | `python scripts/research_scripts/15_decision_value_ceiling.py --seeds 0 1 2 3 4` | `table_x_decision_value_ceiling.csv` |
| Learning curve | `python scripts/research_scripts/17_learning_curve.py` | `table_x_learning_curve.csv` |
| §VI-K Backblaze check | `python scripts/research_scripts/05_backblaze_sanity.py` | `table_ix_backblaze.csv` |
| §VI-L detection timing | `python run_offset_sens.py` | `table_x_detection_offset_sensitivity.json` |
| §VI-M walkthrough | `python scripts/research_scripts/19_find_walkthrough.py` | `table_x_walkthrough.csv` |
| §VI-G circular control | `python scripts/research_scripts/24_circular_eval_frozen_ranker.py --seeds 0 1 2 3 4` | `table_x_circular_eval_frozen.csv` |
| §VI-F stochastic response | `python scripts/research_scripts/26_stochastic_intervention.py --seeds 0 1 2 3 4` | `table_x_stochastic_intervention.csv` |
| §VI-F forced-action / abstention | `python scripts/research_scripts/27_no_action_faithful.py` | `table_x_no_action_faithful.csv` |
| §VI-J lag scale | `python scripts/research_scripts/25_lag_mismatch.py --archetypes DI SE CM --seeds 0 1 2 3 4` | `table_x_lag_mismatch.csv` |
| Guarded explanation study | `python scripts/research_scripts/20_guarded_explanation_study.py` | `table_x_guarded_*` |

`PYTHONHASHSEED=0` is required, not cosmetic. `dacri/dacri/ranking/harness.py` seeds the
per-candidate stochastic-response RNG from `hash(candidate_name)`, and CPython randomizes
`str` hashing per process. Without a fixed hash seed the §VI-F stochastic-response numbers
change between runs of identical code.

The intervention begins at `detection_time + intervention_delay`, not at
disruption injection. This timing applies to the main ranking, cost,
OOD, graph, transfer, and sensitivity runs.

The ranking studies use the controlled proxy
`detection_time = injection_time + detection_offset` (default 5), not the
threshold-crossing output of a particular detector. `run_offset_sens.py`
tests offsets 3/5/10/14. Detector and ranking results should not be described
as one end-to-end evaluation.

Build the guarded-study packets and estimate cost without making API calls:

```bash
PYTHONPATH=. python scripts/research_scripts/20_guarded_explanation_study.py \
  --dry-run
```

For an actual run, set `DEEPSEEK_API_KEY` in the process environment. Do not
store the key in the repository. The recorded run used API identifier
`deepseek-v4-flash`, 90 packets, three generations per packet, and two model
prompting conditions, for 540 calls.

To verify whether the saved generations can be re-analyzed against packets
rebuilt in the current environment without making another API call:

```bash
PYTHONPATH=. python scripts/research_scripts/20_guarded_explanation_study.py \
  --analyze-existing
```

This path first checks the saved packet/action mapping against the rebuilt
mapping and aborts before writing if they differ. The authoritative recorded
results are `outputs/tables/table_x_guarded_explanation_raw.csv` and the
matching `table_x_guarded_*` summaries. They contain 1,080 rows across
template, generic, evidence-constrained, and guarded conditions; only the two
model conditions consume API calls. The recorded run used 525,159 prompt
tokens and 147,383 completion tokens.

The manuscript reports only automatic fixed-decision preservation, structured
checks, first-pass acceptance, paired prompt comparison, and fallback behavior.
No human audit was completed. The study therefore does not validate usefulness,
style, human factors, or complete semantic faithfulness. An earlier, superseded explanation study and its outputs are not part of
this artifact.

## Note on running the test suite

`pytest tests/` may segfault on some platforms when torch (LSTM-AE / USAD /
MTAD-GAT) and tigramite (PCMCI) are loaded in the same process — this is a
native-library interaction, not a logic error. Run module groups separately:

```bash
pytest tests/test_ranking.py tests/test_losses.py tests/test_bench.py   # no torch
pytest tests/test_detection.py                                          # torch only
pytest tests/test_discovery.py                                          # tigramite only
```

## Scope

All ranking and attribution results are CriticalSCM-Bench v1 specific
(within-simulator). The guarded LLM study is a constrained secondary renderer
study and does not establish operational usefulness. The Backblaze check
supports the detection layer only; it does not validate intervention ranking.
The intervention-cost term is a stylized benchmark proxy, not a monetary cost
calibrated from operations.
See the paper's Limitations section for the circular-evaluation caveat.
