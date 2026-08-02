"""Temporal DAG with lagged edges."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class LagDistribution:
    kind: Literal["constant", "uniform", "discrete"]
    params: dict

    def sample(self, rng: np.random.Generator) -> int:
        if self.kind == "constant":
            return int(self.params["value"])
        if self.kind == "uniform":
            return int(rng.integers(self.params["low"], self.params["high"] + 1))
        if self.kind == "discrete":
            return int(rng.choice(self.params["values"], p=self.params["probs"]))
        raise ValueError(f"unknown lag kind: {self.kind}")

    def expected(self) -> float:
        if self.kind == "constant":
            return float(self.params["value"])
        if self.kind == "uniform":
            return 0.5 * (self.params["low"] + self.params["high"])
        if self.kind == "discrete":
            return float(np.dot(self.params["values"], self.params["probs"]))
        raise ValueError(self.kind)


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    weight: float
    lag: LagDistribution


@dataclass
class TemporalDAG:
    archetype: str
    nodes: list[str]
    edges: list[Edge]
    time_unit: Literal["day", "week"]
    ar_order: int
    seasonal_period: int | None = None

    def __post_init__(self) -> None:
        self._node_idx = {n: i for i, n in enumerate(self.nodes)}
        self._parents: dict[str, list[Edge]] = {n: [] for n in self.nodes}
        self._children: dict[str, list[Edge]] = {n: [] for n in self.nodes}
        for e in self.edges:
            self._parents[e.dst].append(e)
            self._children[e.src].append(e)

    def node_idx(self, node: str) -> int:
        return self._node_idx[node]

    def parents(self, node: str) -> list[Edge]:
        return self._parents[node]

    def children(self, node: str) -> list[Edge]:
        return self._children[node]

    def ancestors(self, node: str) -> set[str]:
        seen: set[str] = set()
        stack = [node]
        while stack:
            cur = stack.pop()
            for e in self._parents[cur]:
                if e.src not in seen:
                    seen.add(e.src)
                    stack.append(e.src)
        return seen

    def descendants(self, node: str) -> set[str]:
        seen: set[str] = set()
        stack = [node]
        while stack:
            cur = stack.pop()
            for e in self._children[cur]:
                if e.dst not in seen:
                    seen.add(e.dst)
                    stack.append(e.dst)
        return seen

    def topo_sort(self) -> list[str]:
        in_deg = {n: 0 for n in self.nodes}
        for e in self.edges:
            in_deg[e.dst] += 1
        ready = [n for n, d in in_deg.items() if d == 0]
        out: list[str] = []
        while ready:
            n = ready.pop()
            out.append(n)
            for e in self._children[n]:
                in_deg[e.dst] -= 1
                if in_deg[e.dst] == 0:
                    ready.append(e.dst)
        if len(out) != len(self.nodes):
            raise ValueError("DAG has a cycle")
        return out

    def adjacency_matrix(self) -> np.ndarray:
        d = len(self.nodes)
        A = np.zeros((d, d), dtype=float)
        for e in self.edges:
            A[self._node_idx[e.src], self._node_idx[e.dst]] = e.weight
        return A

    @classmethod
    def from_json(cls, path: str) -> "TemporalDAG":
        with open(path) as f:
            data = json.load(f)
        edges = [
            Edge(
                src=e["src"],
                dst=e["dst"],
                weight=float(e["weight"]),
                lag=LagDistribution(kind=e["lag"]["kind"], params=dict(e["lag"]["params"])),
            )
            for e in data["edges"]
        ]
        return cls(
            archetype=data["archetype"],
            nodes=list(data["nodes"]),
            edges=edges,
            time_unit=data["time_unit"],
            ar_order=int(data["ar_order"]),
            seasonal_period=data.get("seasonal_period"),
        )

    def to_json(self, path: str) -> None:
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {
            "archetype": self.archetype,
            "nodes": self.nodes,
            "edges": [
                {
                    "src": e.src,
                    "dst": e.dst,
                    "weight": e.weight,
                    "lag": {"kind": e.lag.kind, "params": e.lag.params},
                }
                for e in self.edges
            ],
            "time_unit": self.time_unit,
            "ar_order": self.ar_order,
            "seasonal_period": self.seasonal_period,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
