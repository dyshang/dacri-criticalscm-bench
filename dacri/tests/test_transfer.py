"""Tests for §7.6 schema transfer protocol."""
from __future__ import annotations

import numpy as np
import pandas as pd

from dacri.transfer import SchemaTransfer


def test_inverse_cdf_preserves_rank() -> None:
    rng = np.random.default_rng(0)
    source = pd.DataFrame({"severity": rng.normal(0, 2, 200), "criticality": rng.exponential(1.0, 200)})
    target = pd.DataFrame({"severity": rng.normal(5, 0.5, 50), "criticality": rng.exponential(0.3, 50)})

    st = SchemaTransfer()
    st.fit_source(source, source_y=rng.normal(0, 1, 200), source_lags=rng.integers(1, 10, 200))
    aligned = st.transform_target_features(target)

    # ranks within each column should be preserved
    for col in target.columns:
        r_in = target[col].rank().to_numpy()
        r_out = aligned[col].rank().to_numpy()
        np.testing.assert_array_equal(r_in.argsort(), r_out.argsort())


def test_lag_rescaling_math() -> None:
    st = SchemaTransfer()
    st.fit_source(
        pd.DataFrame({"x": [1, 2, 3]}),
        source_y=np.array([1.0, 2.0, 3.0]),
        source_lags=np.array([4.0, 6.0, 8.0]),  # median = 6
    )
    out = st.rescale_lags(np.array([2.0, 3.0, 4.0]), target_median_lag=3.0)
    # target_median=3, source_median=6 → multiply by 2.0
    np.testing.assert_allclose(out, [4.0, 6.0, 8.0])


def test_y_rescaling_matches_source_moments() -> None:
    rng = np.random.default_rng(1)
    src_y = rng.normal(10.0, 3.0, 500)
    tgt_y = rng.normal(-2.0, 0.5, 100)
    st = SchemaTransfer()
    st.fit_source(pd.DataFrame({"x": np.zeros(500)}), source_y=src_y, source_lags=np.ones(500))
    rescaled = st.rescale_y(tgt_y)
    assert abs(rescaled.mean() - src_y.mean()) < 0.5
    assert abs(rescaled.std() - src_y.std()) < 0.5
