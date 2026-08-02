"""Tests for the detection layer (§5.1, §8.2, §8.3)."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from dacri.detection import (
    EWMADetector,
    IsolationForestDetector,
    available_detectors,
    event_precision_recall_f1,
)


def _signal_with_anomaly(T: int = 200, anomaly_t: int = 120, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, (T, 2))
    x[anomaly_t : anomaly_t + 20, 0] += 6.0
    return x


def test_ewma_fits_and_scores() -> None:
    x = _signal_with_anomaly()
    det = EWMADetector().fit(x[:100])
    scores = det.score(x)
    assert scores.shape == (x.shape[0],)
    assert scores[150] > scores[50]


def test_detector_rejects_empty_nonfinite_and_wrong_feature_count() -> None:
    det = EWMADetector().fit(np.zeros((10, 2)))
    with pytest.raises(ValueError, match="non-empty"):
        det.score(np.empty((0, 2)))
    with pytest.raises(ValueError, match="finite"):
        det.score(np.array([[0.0, np.nan]]))
    with pytest.raises(ValueError, match="feature count mismatch"):
        det.score(np.zeros((10, 1)))


def test_isolation_forest_fits_and_scores() -> None:
    x = _signal_with_anomaly()
    det = IsolationForestDetector(random_state=0).fit(x[:100])
    scores = det.score(x)
    assert scores.shape == (x.shape[0],)
    assert scores[130:140].mean() > scores[50:60].mean()


def test_available_detectors_includes_torch_methods() -> None:
    out = available_detectors(include_torch=True)
    assert "ewma_mad" in out
    assert "isolation_forest" in out
    assert "lstm_ae" in out or "usad" in out or "mtad_gat" in out


def test_event_metrics_perfect_score() -> None:
    scores = np.zeros(100)
    scores[50] = 1.0
    m = event_precision_recall_f1(scores, threshold=0.5, events=[51], tolerance=5)
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0


def test_event_metrics_miss() -> None:
    scores = np.zeros(100)
    m = event_precision_recall_f1(scores, threshold=0.5, events=[51])
    assert m["recall"] == 0.0


def test_event_metrics_reject_empty_scores() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        event_precision_recall_f1(np.array([]), threshold=0.5, events=[])


@pytest.mark.parametrize("detector_cls", [EWMADetector, IsolationForestDetector])
def test_detector_score_after_fit_required(detector_cls) -> None:
    det = detector_cls()
    with pytest.raises((RuntimeError, NotFittedError)):
        det.score(np.zeros((10, 2)))
