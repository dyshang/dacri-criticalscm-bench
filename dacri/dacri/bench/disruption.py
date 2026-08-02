"""Disruption templates and injection logic."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


SeverityKind = Literal["multiplicative", "additive", "absolute"]
OnsetKind = Literal["abrupt", "ramp"]


@dataclass(frozen=True)
class DisruptionTemplate:
    name: str
    target_node: str
    severity_kind: SeverityKind
    severity_range: tuple[float, float]
    onset_kind: OnsetKind
    onset_duration_range: tuple[int, int]
    persistence_range: tuple[int, int]


@dataclass(frozen=True)
class DisruptionEvent:
    template_name: str
    target_node: str
    injection_time: int
    severity: float
    severity_kind: SeverityKind
    onset_kind: OnsetKind
    onset_duration: int
    persistence: int

    def is_active(self, t: int) -> bool:
        return self.injection_time <= t < self.injection_time + self.onset_duration + self.persistence

    def severity_at(self, t: int) -> float:
        rel = t - self.injection_time
        if rel < 0 or rel >= self.onset_duration + self.persistence:
            return 1.0 if self.severity_kind == "multiplicative" else 0.0
        if self.onset_kind == "abrupt" or self.onset_duration == 0:
            return self.severity
        if rel < self.onset_duration:
            ramp = (rel + 1) / self.onset_duration
            if self.severity_kind == "multiplicative":
                return 1.0 + (self.severity - 1.0) * ramp
            return self.severity * ramp
        return self.severity

    def apply(self, value: float, t: int) -> float:
        if not self.is_active(t):
            return value
        s = self.severity_at(t)
        if self.severity_kind == "multiplicative":
            return value * s
        if self.severity_kind == "additive":
            return value + s
        if self.severity_kind == "absolute":
            return s
        raise ValueError(self.severity_kind)


def sample_event(
    template: DisruptionTemplate,
    time_range: tuple[int, int],
    rng: np.random.Generator,
) -> DisruptionEvent:
    sev = float(rng.uniform(*template.severity_range))
    on = int(rng.integers(template.onset_duration_range[0], template.onset_duration_range[1] + 1))
    persist = int(rng.integers(template.persistence_range[0], template.persistence_range[1] + 1))
    t = int(rng.integers(time_range[0], time_range[1] + 1))
    return DisruptionEvent(
        template_name=template.name,
        target_node=template.target_node,
        injection_time=t,
        severity=sev,
        severity_kind=template.severity_kind,
        onset_kind=template.onset_kind,
        onset_duration=on,
        persistence=persist,
    )
