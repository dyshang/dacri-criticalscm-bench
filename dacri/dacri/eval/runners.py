"""Bench-side episode generation + detector evaluation (§8.2, §8.3)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from dacri.bench import ARSimulator, DisruptionTemplate, Episode, sample_event
from dacri.bench import TemporalDAG
from dacri.bench.generator import NodeCalibration
from dacri.detection.base import AnomalyDetector
from dacri.detection.metrics import auprc_at_operating, event_precision_recall_f1
from dacri.eval import calibrate_threshold, first_crossing


def generate_episode(
    dag: TemporalDAG,
    calibrations: dict[str, NodeCalibration],
    templates: list[DisruptionTemplate],
    n_steps: int,
    seed: int,
    inject_t_range: tuple[int, int] | None = None,
) -> Episode:
    """Generate one bench episode: sample a disruption from `templates`, inject it."""
    rng = np.random.default_rng(seed)
    template = templates[int(rng.integers(0, len(templates)))]
    if inject_t_range is None:
        inject_t_range = (n_steps // 4, n_steps // 2)
    event = sample_event(template, inject_t_range, rng)
    sim = ARSimulator(dag, calibrations, seed=seed)
    traj = sim.simulate(n_steps, disruption_schedule=[event])
    return Episode(
        archetype=dag.archetype,
        seed=seed,
        trajectory=traj,
        event=event,
        true_dag=dag,
    )


@dataclass
class DetectorBenchResult:
    archetype: str
    method: str
    seed: int
    n_episodes: int
    far_target_per_month: float
    threshold: float
    median_detection_delay: float        # conditional on detection (legacy)
    delay_iqr_low: float
    delay_iqr_high: float
    detection_rate: float
    censored_median_delay: float         # Bug 2 fix: undetected → n_steps
    censored_iqr_low: float
    censored_iqr_high: float
    event_precision: float
    event_recall: float
    event_f1: float
    auprc: float
    raw_delays: list[float] = field(default_factory=list)
    raw_injection_times: list[int] = field(default_factory=list)
    raw_detection_times: list[int | None] = field(default_factory=list)


def evaluate_detector_on_archetype(
    detector: AnomalyDetector,
    dag: TemporalDAG,
    calibrations: dict[str, NodeCalibration],
    templates: list[DisruptionTemplate],
    n_episodes: int,
    n_clean_steps: int,
    n_episode_steps: int,
    far_per_month: float,
    steps_per_month: int,
    base_seed: int,
    detection_tolerance: int = 10,
) -> DetectorBenchResult:
    """Fit detector on a clean trajectory, calibrate threshold, evaluate on episodes."""
    # Generate a long non-disrupted trajectory for detector fitting and threshold
    # calibration. Using the same clean trajectory for both fitting and calibration
    # is the standard approach for unsupervised detectors; the paper's §8.1 note
    # that "detector thresholds are tuned on validation" refers to this clean
    # validation-equivalent trajectory (drawn from the non-disrupted regime),
    # not from held-out disrupted episodes.
    clean_sim = ARSimulator(dag, calibrations, seed=base_seed)
    clean_traj = clean_sim.simulate(n_clean_steps)
    detector.fit(clean_traj.values)

    clean_scores = detector.score(clean_traj.values)
    threshold = calibrate_threshold(
        clean_scores, far_per_month=far_per_month, steps_per_month=steps_per_month
    )

    delays: list[float] = []
    injection_times: list[int] = []
    detection_times: list[int | None] = []
    all_scores: list[np.ndarray] = []
    all_events: list[int] = []

    for i in range(n_episodes):
        ep_seed = base_seed * 10_000 + i
        ep = generate_episode(dag, calibrations, templates, n_episode_steps, seed=ep_seed)
        scores = detector.score(ep.trajectory.values)
        det_t = first_crossing(scores, threshold, after=0)
        inj_t = ep.event.injection_time
        injection_times.append(inj_t)
        if det_t is not None and det_t >= inj_t:
            delays.append(float(det_t - inj_t))
            detection_times.append(int(det_t))
        else:
            delays.append(float("nan"))
            detection_times.append(None)
        all_scores.append(scores)
        all_events.append(inj_t + i * n_episode_steps)

    delays_arr = np.asarray(delays, dtype=float)
    finite = delays_arr[np.isfinite(delays_arr)]
    if finite.size:
        median_delay = float(np.median(finite))
        iqr_lo = float(np.quantile(finite, 0.25))
        iqr_hi = float(np.quantile(finite, 0.75))
    else:
        median_delay = iqr_lo = iqr_hi = float("nan")
    detection_rate = float(finite.size / max(n_episodes, 1))

    # Bug 2 fix: censored delays — undetected episodes are assigned the
    # full episode horizon so cross-detector medians are comparable even
    # when detection rates differ. The conditional median above is kept
    # but should always be read alongside detection_rate.
    censored = np.where(np.isfinite(delays_arr), delays_arr, float(n_episode_steps))
    censored_median = float(np.median(censored)) if censored.size else float("nan")
    censored_lo = float(np.quantile(censored, 0.25)) if censored.size else float("nan")
    censored_hi = float(np.quantile(censored, 0.75)) if censored.size else float("nan")

    concat_scores = np.concatenate(all_scores)
    metrics = event_precision_recall_f1(
        concat_scores, threshold=threshold, events=all_events, tolerance=detection_tolerance
    )
    auprc = auprc_at_operating(concat_scores, events=all_events, tolerance=detection_tolerance)

    return DetectorBenchResult(
        archetype=dag.archetype,
        method=detector.name,
        seed=base_seed,
        n_episodes=n_episodes,
        far_target_per_month=far_per_month,
        threshold=float(threshold),
        median_detection_delay=median_delay,
        delay_iqr_low=iqr_lo,
        delay_iqr_high=iqr_hi,
        detection_rate=detection_rate,
        censored_median_delay=censored_median,
        censored_iqr_low=censored_lo,
        censored_iqr_high=censored_hi,
        event_precision=float(metrics["precision"]),
        event_recall=float(metrics["recall"]),
        event_f1=float(metrics["f1"]),
        auprc=auprc,
        raw_delays=delays,
        raw_injection_times=injection_times,
        raw_detection_times=detection_times,
    )
