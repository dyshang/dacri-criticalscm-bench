"""Episode dataclass — trajectory + injected event + ground-truth graph + Y labels."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .disruption import DisruptionEvent
from .generator import Trajectory
from .graph import TemporalDAG


@dataclass
class Episode:
    archetype: str
    seed: int
    trajectory: Trajectory
    event: DisruptionEvent
    true_dag: TemporalDAG
    detection_time: Optional[int] = None
    candidate_set: Optional[list[str]] = None
    y_labels: Optional[dict[str, float]] = None

    @property
    def root_cause(self) -> str:
        return self.event.target_node

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "archetype": self.archetype,
            "seed": self.seed,
            "node_order": self.trajectory.node_order,
            "time_unit": self.trajectory.time_unit,
            "event": {
                "template_name": self.event.template_name,
                "target_node": self.event.target_node,
                "injection_time": self.event.injection_time,
                "severity": self.event.severity,
                "severity_kind": self.event.severity_kind,
                "onset_kind": self.event.onset_kind,
                "onset_duration": self.event.onset_duration,
                "persistence": self.event.persistence,
            },
            "detection_time": self.detection_time,
            "candidate_set": self.candidate_set,
            "y_labels": self.y_labels,
        }
        np.savez(
            path,
            values=self.trajectory.values,
            mask=self.trajectory.mask,
            meta=np.array(json.dumps(meta)),
        )

    @classmethod
    def load(cls, path: str | Path, dag: TemporalDAG) -> "Episode":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        traj = Trajectory(
            values=data["values"],
            mask=data["mask"].astype(bool),
            node_order=meta["node_order"],
            time_unit=meta["time_unit"],
        )
        ev = DisruptionEvent(**meta["event"])
        return cls(
            archetype=meta["archetype"],
            seed=meta["seed"],
            trajectory=traj,
            event=ev,
            true_dag=dag,
            detection_time=meta["detection_time"],
            candidate_set=meta["candidate_set"],
            y_labels=meta["y_labels"],
        )
