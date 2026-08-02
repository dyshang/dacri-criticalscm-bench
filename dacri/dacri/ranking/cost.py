"""Stylized intervention-cost proxy: net value = loss_avoided * phi - cost.

The benchmark treats candidates closer to the service-risk sink as downstream
buffering, emergency-capacity, or allocation actions and assigns them higher
cost than upstream process corrections. This is a modeling convention for
stress-testing policy orderings, not an empirically calibrated monetary-cost
model or a claim about coordination distance.

cost_i = cost_scale * no_action_loss / shortest_path_length(i, service_risk_node)

Scaling by no-action loss keeps the proxy in the same simulated units as
benefit. Cost-scale sensitivity and faithful forced-action accounting are
reported separately because the proxy can materially change policy ordering.
"""
from __future__ import annotations

import numpy as np

from dacri.bench import TemporalDAG
from .candidates import SERVICE_RISK_NODE


def shortest_path_to_sink(dag: TemporalDAG, node: str) -> int:
    """BFS shortest path (in hops) from `node` to the service-risk sink.

    Returns 1 for direct parents, 2 for grandparents, etc.
    If node IS the sink or unreachable, returns a large number (no discount).
    """
    sink = SERVICE_RISK_NODE[dag.archetype]
    if node == sink:
        return 0

    # BFS forward from node toward sink
    visited = {node}
    queue = [(node, 0)]
    while queue:
        current, dist = queue.pop(0)
        for edge in dag.children(current):
            if edge.dst == sink:
                return dist + 1
            if edge.dst not in visited:
                visited.add(edge.dst)
                queue.append((edge.dst, dist + 1))

    # If not reachable forward, try reverse (node is downstream of sink — unusual)
    return len(dag.nodes)  # effectively infinite cost denominator → zero cost


def compute_intervention_costs(
    dag: TemporalDAG,
    candidates: list[str],
    no_action_loss: float,
    cost_scale: float = 0.3,
) -> np.ndarray:
    """Compute per-candidate intervention cost.

    cost_i = cost_scale * no_action_loss / distance(i, sink)

    Scaling by no_action_loss keeps costs commensurate with loss-avoided values
    inside the simulator. It does not calibrate them to real operating costs.
    `cost_scale` controls the strength:
    - 0.0 = no cost (v1 behavior)
    - 0.3 = moderate (default, breaks degeneracy on most episodes)
    - 1.0 = aggressive (buffer almost never wins)
    """
    costs = np.zeros(len(candidates), dtype=float)
    for idx, c in enumerate(candidates):
        dist = shortest_path_to_sink(dag, c)
        if dist == 0:
            # Candidate IS the sink — shouldn't happen but handle gracefully
            costs[idx] = cost_scale * no_action_loss
        else:
            costs[idx] = cost_scale * no_action_loss / dist
    return costs
