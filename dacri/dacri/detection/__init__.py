"""Anomaly detection layer (§5.1, §8.2, §8.3, §8.9)."""

from .base import AnomalyDetector
from .ewma import EWMADetector
from .isolation_forest import IsolationForestDetector
from .metrics import event_precision_recall_f1, auprc_at_operating

__all__ = [
    "AnomalyDetector",
    "EWMADetector",
    "IsolationForestDetector",
    "event_precision_recall_f1",
    "auprc_at_operating",
]


def available_detectors(include_torch: bool = True) -> dict[str, type]:
    """Return name -> class mapping for installed detectors."""
    out: dict[str, type] = {
        "ewma_mad": EWMADetector,
        "isolation_forest": IsolationForestDetector,
    }
    if include_torch:
        try:
            from .lstm_ae import LSTMAutoencoderDetector

            out["lstm_ae"] = LSTMAutoencoderDetector
        except ImportError:
            pass
        try:
            from .usad import USADDetector

            out["usad"] = USADDetector
        except ImportError:
            pass
        try:
            from .mtad_gat import MTADGATDetector

            out["mtad_gat"] = MTADGATDetector
        except ImportError:
            pass
    return out
