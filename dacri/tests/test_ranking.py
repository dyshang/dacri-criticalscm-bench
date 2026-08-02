"""Smoke tests for the ranker (§8.5)."""
from __future__ import annotations

import numpy as np
import pytest

from dacri.archetypes import build_di
from dacri.calibration import load_disruption_library
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.losses import DILoss
from dacri.ranking import (
    EqualWeightRanker,
    HumanRuleRanker,
    SeverityOnlyRanker,
    ndcg_at_k,
    top_k_precision,
    total_loss_avoided,
)
from dacri.ranking.features import extract_features, intervention_feasibility
from dacri.ranking.harness import build_ranking_dataset, evaluate_ranker, train_lambdamart


def test_top_k_precision_and_ndcg() -> None:
    ranked = ["a", "b", "c", "d"]
    assert top_k_precision(ranked, "a", 1) == 1.0
    assert top_k_precision(ranked, "c", 1) == 0.0
    assert top_k_precision(ranked, "c", 3) == 1.0
    rel = {"a": 1.0, "b": 0.5, "c": 2.0, "d": 0.0}
    assert ndcg_at_k(ranked, rel, 1) < 1.0  # not optimal — c outranks a
    perfect = ["c", "a", "b", "d"]
    assert ndcg_at_k(perfect, rel, 4) == pytest.approx(1.0)


def test_total_loss_avoided_normalization() -> None:
    rel = {"a": 5.0, "b": 1.0}
    assert total_loss_avoided(["a", "b"], rel, no_action_loss=10.0) == 0.5
    assert total_loss_avoided(["b", "a"], rel, no_action_loss=10.0) == 0.1


def test_intervention_feasibility_parameters_are_exposed() -> None:
    # At two standard deviations from baseline, the default clips to the v1 floor.
    assert intervention_feasibility(level=2.0, mean=0.0, std=1.0) == pytest.approx(0.1)
    # The sensitivity script can audit alternative alpha/floor choices without
    # changing the main-table default.
    assert intervention_feasibility(level=2.0, mean=0.0, std=1.0, alpha=0.25, floor=0.0) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        intervention_feasibility(level=0.0, mean=0.0, std=1.0, alpha=-1.0)


def test_extract_features_preserves_partial_edge_override() -> None:
    values = np.arange(20, dtype=float).reshape(10, 2)
    features = extract_features(
        candidate="a",
        target_node="b",
        archetype="TEST",
        trajectory_values=values,
        trajectory_nodes=["a", "b"],
        detection_time=5,
        injection_time=2,
        edge_lag=4.5,
    )
    assert features.causal_strength == pytest.approx(0.1)
    assert features.edge_lag == pytest.approx(4.5)


def test_di_ranker_pipeline_smoke() -> None:
    dag = build_di()
    cal = di_cal(dag)
    templates = load_disruption_library("configs/disruptions_di.yaml")
    train = build_ranking_dataset(
        dag=dag, cal=cal, templates=templates, loss_class=DILoss,
        loss_horizon=30, n_episodes=4, n_steps=80, base_seed=0,
    )
    test = build_ranking_dataset(
        dag=dag, cal=cal, templates=templates, loss_class=DILoss,
        loss_horizon=30, n_episodes=3, n_steps=80, base_seed=99,
    )
    lm = train_lambdamart(train, random_state=0, n_estimators=20)
    res = evaluate_ranker(lm, test, "DI", "lambdamart")
    assert 0.0 <= res.top1 <= 1.0
    assert 0.0 <= res.ndcg5 <= 1.0
    assert np.isfinite(res.loss_avoided_mean)


def test_baselines_produce_valid_rankings() -> None:
    dag = build_di()
    cal = di_cal(dag)
    templates = load_disruption_library("configs/disruptions_di.yaml")
    test = build_ranking_dataset(
        dag=dag, cal=cal, templates=templates, loss_class=DILoss,
        loss_horizon=30, n_episodes=3, n_steps=80, base_seed=42,
    )
    for ranker in [
        SeverityOnlyRanker(),
        EqualWeightRanker(),
        HumanRuleRanker(dag=dag, target_node="downtime_risk").fit(),
    ]:
        res = evaluate_ranker(ranker, test, "DI", ranker.name)
        assert res.n_episodes == 3
        assert 0.0 <= res.top1 <= 1.0
