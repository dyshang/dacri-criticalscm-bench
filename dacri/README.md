# `dacri/` — package setup and data

This directory holds the benchmark, the evaluation harness, and the drivers.
Two other documents cover the rest, without repeating this one:

- [`REPRODUCE.md`](REPRODUCE.md) — the exact command that regenerates each table
- [`../README.md`](../README.md) — which stored file backs which manuscript element

## Environment

Pinned to **Python 3.11** (`.python-version`, and `requires-python` in
`pyproject.toml`). Supported range is `>= 3.10, < 3.13`, and `requirements.txt`
holds numpy below 2.0 and scikit-learn below 1.5. Both pins are load-bearing for
the stored tables: numpy 2.x reductions differ from 1.26 in the last place, and
where a rank is a near-tie that is enough to move an NDCG figure by about 0.002.
Python 3.13 is excluded because it forces numpy 2.x, and because
`scikit-learn 1.4.x` carries a build-dependency pin on a non-existent
`numpy==2.0.0rc1` that breaks source installs there. On 3.13, install 3.11 or
3.12 first, e.g. `pyenv install 3.11.10 && pyenv local 3.11.10`.

`pip install -e ".[dev]"` and `pip install -r requirements.txt` resolve to the
same versions; if you change one, change the other.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"      # or: pip install -r requirements.txt pytest
pytest tests/ -m "not slow"  # 104 non-slow unit tests
```

`pytest tests/` may segfault on some platforms when torch (LSTM-AE / USAD /
MTAD-GAT) and tigramite (PCMCI) load in one process. That is a native-library
interaction, not a logic error. Run the groups separately:

```bash
pytest tests/test_ranking.py tests/test_losses.py tests/test_bench.py   # no torch
pytest tests/test_detection.py                                          # torch only
pytest tests/test_discovery.py                                          # tigramite only
```

CI (`.github/workflows/dacri-tests.yml`) installs the package into a clean
Ubuntu + Python 3.11 image and runs the unit tests. It covers the synthetic
pipeline only; the real-data check below needs a separate download.

## Public data for the §VI-K Backblaze check

The detection-layer check runs against one quarter of Backblaze drive stats,
about 1 GB compressed and 10 GB extracted, gitignored under `data/raw/backblaze/`.

```bash
PYTHONPATH=. python scripts/00_fetch_data.py --year 2024 --quarter 1
PYTHONPATH=. python scripts/research_scripts/05_backblaze_sanity.py
```

If Backblaze changes its URL scheme, update `BACKBLAZE_URL_TEMPLATE` at the top of
`dacri/calibration/backblaze.py`. CI does not download this data, so
`outputs/tables/table_ix_backblaze.csv` is not regenerated on push; the tracked
copy comes from the most recent local run.

## Layout

```
dacri/          package: bench, archetypes, calibration, losses, transfer,
                detection, discovery, ranking, explanation, eval, utils
configs/        archetype DAGs and disruption libraries (YAML/JSON)
scripts/        numbered end-to-end drivers; research_scripts/ holds the
                secondary studies
tests/          pytest unit tests
data/           gitignored; downloaded public sources
outputs/        tables/ (cited evidence), raw/ (per-episode JSON), logs/
```

## Simulator interface

```python
sim = ARSimulator(dag, calibrations, seed=0)
factual = sim.simulate(n_steps=240, disruption_schedule=[event])
cf = counterfactual_rollout(sim, event, stabilize_node="recovery_yield",
                            n_steps=240, seed=0)
y_avoided = compute_loss_avoided(factual, cf, loss_fn, horizon=30)
```

`counterfactual_rollout(..., stabilize_node=i)` implements `do(stabilize i)` by
replaying the same seed and clamping KPI `i` to its calibrated baseline mean from
detection time onward. Partial strength and post-detection delay are explicit
sensitivity parameters.
