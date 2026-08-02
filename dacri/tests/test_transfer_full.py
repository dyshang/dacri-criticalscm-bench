"""End-to-end smoke test for §8.8 transfer."""
from __future__ import annotations

import numpy as np
import pandas as pd

from dacri.archetypes import build_di, build_se
from dacri.calibration import load_disruption_library
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.losses import DILoss, SELoss
from dacri.ranking import FEATURE_NAMES
from dacri.ranking.harness import (
    build_ranking_dataset,
    evaluate_ranker,
    train_lambdamart,
    RankingDataPoint,
)
from dacri.transfer import SchemaTransfer


def test_di_to_se_transfer_pipeline() -> None:
    di_dag = build_di()
    di_cal_v = di_cal(di_dag)
    di_templates = load_disruption_library("configs/disruptions_di.yaml")
    di_train = build_ranking_dataset(
        dag=di_dag, cal=di_cal_v, templates=di_templates, loss_class=DILoss,
        loss_horizon=30, n_episodes=4, n_steps=80, base_seed=0,
    )

    se_dag = build_se()
    se_cal_v = se_cal(se_dag)
    se_templates = load_disruption_library("configs/disruptions_se.yaml")
    se_test = build_ranking_dataset(
        dag=se_dag, cal=se_cal_v, templates=se_templates, loss_class=SELoss,
        loss_horizon=21, n_episodes=3, n_steps=80, base_seed=99,
    )

    lm_source = train_lambdamart(di_train, random_state=0, n_estimators=30)

    fm = np.concatenate([dp.feature_matrix for dp in di_train if dp.feature_matrix.size], axis=0)
    y = np.concatenate([dp.y_labels for dp in di_train if dp.y_labels.size], axis=0)
    lags = fm[:, FEATURE_NAMES.index("edge_lag")]
    df = pd.DataFrame(fm, columns=FEATURE_NAMES)
    st = SchemaTransfer()
    st.fit_source(df, source_y=y, source_lags=lags)

    transformed = []
    for dp in se_test:
        if dp.feature_matrix.size == 0:
            transformed.append(dp); continue
        d = pd.DataFrame(dp.feature_matrix, columns=FEATURE_NAMES)
        d_t = st.transform_target_features(d)
        transformed.append(RankingDataPoint(
            episode_seed=dp.episode_seed,
            candidates=dp.candidates,
            feature_matrix=d_t.to_numpy(),
            y_labels=dp.y_labels,
            true_root=dp.true_root,
            no_action_loss=dp.no_action_loss,
        ))

    res = evaluate_ranker(lm_source, transformed, "SE", "lambdamart_DI_to_SE")
    assert res.n_episodes == 3
    assert 0.0 <= res.top3 <= 1.0
    assert np.isfinite(res.loss_avoided_mean)
