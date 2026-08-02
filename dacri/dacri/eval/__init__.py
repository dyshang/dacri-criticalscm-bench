"""§8.1 utilities: seed, split, bootstrap, threshold, lead-time."""

from .seed import set_global_seed, derive_seed
from .split import split_episodes
from .bootstrap import bootstrap_ci, paired_bootstrap_ci
from .threshold import calibrate_threshold, calibrate_threshold_quantile, count_threshold_crossings
from .leadtime import first_crossing, lead_time
from .runners import (
    generate_episode,
    evaluate_detector_on_archetype,
    DetectorBenchResult,
)

__all__ = [
    "set_global_seed",
    "derive_seed",
    "split_episodes",
    "bootstrap_ci",
    "paired_bootstrap_ci",
    "calibrate_threshold",
    "calibrate_threshold_quantile",
    "count_threshold_crossings",
    "first_crossing",
    "lead_time",
    "generate_episode",
    "evaluate_detector_on_archetype",
    "DetectorBenchResult",
]
