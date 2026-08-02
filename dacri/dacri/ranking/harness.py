"""Episode-level ranking dataset construction + evaluation orchestration."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from dacri.bench import (
    ARSimulator,
    DisruptionTemplate,
    Episode,
    TemporalDAG,
    compute_loss_avoided,
    counterfactual_rollout,
    sample_event,
)
from dacri.bench.generator import NodeCalibration

from .candidates import SERVICE_RISK_NODE
from .cost import compute_intervention_costs
from .features import (
    FEASIBILITY_ALPHA,
    FEASIBILITY_FLOOR,
    FEATURE_NAMES,
    extract_features,
    intervention_feasibility,
)
from .metrics import ndcg_at_k, top_k_precision, total_loss_avoided


@dataclass
class RankingDataPoint:
    episode_seed: int
    candidates: list[str]
    feature_matrix: np.ndarray  # [n_candidates, n_features]
    y_labels: np.ndarray        # [n_candidates], net value floored at 0
    true_root: str
    no_action_loss: float
    # Net value BEFORE the floor at 0 (loss_avoided * phi - cost). Negative
    # entries are candidates whose realized benefit does not cover their cost.
    # The floored y_labels hide these; a faithful policy evaluation that charges
    # failed or wasteful actions needs the pre-floor value. None on datasets
    # built before this field existed.
    net_labels_unfloored: np.ndarray | None = None


@dataclass
class RankerEvalResult:
    archetype: str
    method: str
    n_episodes: int
    top1: float
    top3: float
    top5: float
    ndcg5: float
    loss_avoided_mean: float
    loss_avoided_std: float
    per_episode: list[dict] = field(default_factory=list)


def build_ranking_dataset(
    dag: TemporalDAG,
    cal: dict[str, NodeCalibration],
    templates: list[DisruptionTemplate],
    loss_class,
    loss_horizon: int,
    n_episodes: int,
    n_steps: int,
    base_seed: int,
    detection_offset: int = 5,
    verbose: bool = False,
    candidate_graph: TemporalDAG | None = None,
    use_all_nodes_as_candidates: bool = False,
    feasibility_alpha: float = FEASIBILITY_ALPHA,
    feasibility_floor: float = FEASIBILITY_FLOOR,
    cost_scale: float = 0.3,
    intervention_strength: float = 1.0,
    intervention_delay: int = 0,
    simulator_class=ARSimulator,
    intervention_response_fn=None,
) -> list[RankingDataPoint]:
    """For each episode: build candidate set, extract features, compute Y_{i,e}.

    `candidate_graph` is the graph used for candidate generation and edge features
    (defaults to `dag`). `use_all_nodes_as_candidates=True` forces the no-graph
    regime: every non-target node becomes a candidate and edge features fall back
    to indirect-ancestor defaults. Interventions begin at detection time plus
    `intervention_delay`; the default therefore represents an immediate action
    after detection, not a pre-disruption intervention.
    """
    if intervention_delay < 0:
        raise ValueError("intervention_delay must be non-negative")
    service = SERVICE_RISK_NODE[dag.archetype]
    cgraph = candidate_graph or dag
    if use_all_nodes_as_candidates:
        candidates = sorted(n for n in dag.nodes if n != service)
    else:
        candidates = sorted(cgraph.ancestors(service))
    if not candidates:
        candidates = sorted(n for n in dag.nodes if n != service)
    baseline_means = {n: cal[n].mean for n in dag.nodes}
    baseline_stds = {n: cal[n].std for n in dag.nodes}

    out: list[RankingDataPoint] = []
    for i in range(n_episodes):
        ep_seed = base_seed * 10_000 + i
        rng = np.random.default_rng(ep_seed)
        template = templates[int(rng.integers(0, len(templates)))]
        inj_range = (n_steps // 4, n_steps // 2)
        event = sample_event(template, inj_range, rng)

        sim_factual = simulator_class(dag, cal, seed=ep_seed)
        factual = sim_factual.simulate(n_steps, disruption_schedule=[event])

        loss_fn = loss_class(baseline_means=baseline_means)
        h_end = min(event.injection_time + loss_horizon, n_steps)
        factual_slice = factual.slice(event.injection_time, h_end)
        no_action_loss = loss_fn(factual_slice)

        det_time = min(event.injection_time + detection_offset, n_steps - 1)
        # Bug 1 fix: no_graph regime must pass candidate_graph=None so the
        # extractor cannot reach the true dag via fallback edge lookup.
        edge_graph = None if use_all_nodes_as_candidates else cgraph
        features_arr = []
        for c in candidates:
            f = extract_features(
                candidate=c,
                target_node=service,
                archetype=dag.archetype,
                trajectory_values=factual.values,
                trajectory_nodes=list(factual.node_order),
                detection_time=det_time,
                injection_time=event.injection_time,
                candidate_graph=edge_graph,
                calibration_means=baseline_means,
                calibration_stds=baseline_stds,
                feasibility_alpha=feasibility_alpha,
                feasibility_floor=feasibility_floor,
            )
            features_arr.append(f.to_array())
        feature_matrix = (
            np.stack(features_arr, axis=0)
            if features_arr
            else np.zeros((0, len(FEATURE_NAMES)))
        )

        node_order = list(factual.node_order)
        y_labels = []
        for c in candidates:
            intervention_start = min(det_time + intervention_delay, n_steps - 1)
            schedule = None
            if intervention_response_fn is not None:
                # Deterministic per (episode, candidate): seed the sampler from
                # the episode seed and candidate so factual/counterfactual and
                # any re-run reproduce the same realized response.
                resp_rng = np.random.default_rng(
                    (ep_seed * 1_000_003) ^ (hash(c) & 0xFFFFFFFF)
                )
                schedule = intervention_response_fn(
                    resp_rng, n_steps, intervention_start, c
                )
            factual_sim, cf_sim = counterfactual_rollout(
                sim_factual,
                event,
                stabilize_node=c,
                n_steps=n_steps,
                seed=ep_seed,
                intervention_strength=intervention_strength,
                intervention_start=intervention_start,
                intervention_schedule=schedule,
            )
            # Measure avoided loss over [injection_time, h_end] — the same window as
            # no_action_loss above. Integrating from t=0 (the previous behaviour)
            # credited interventions with suppressing pre-injection baseline-noise
            # excess, which inflated loss avoided (values > 1.0) and the gap over
            # severity. See scripts/diag_window.py.
            y_i = compute_loss_avoided(
                factual_sim, cf_sim, loss_fn, horizon=h_end, start=event.injection_time
            )
            # Feasibility weighting (§5.4): a candidate already far from baseline at
            # detection is only partially recoverable, so realized loss avoided is
            # discounted. This is intended to make the highest-Y candidate
            # episode-dependent rather than the structural buffer-node constant, but at
            # v1 scale it only partially does so: the buffer node remains argmax-Y in
            # 99.9% (DI) / 99.7% (SE) of episodes (see scripts/12_agreement_rate.py),
            # which is why ConstantBufferRanker is such a strong baseline.
            feas = intervention_feasibility(
                level=float(factual.values[det_time, node_order.index(c)]),
                mean=cal[c].mean,
                std=cal[c].std,
                alpha=feasibility_alpha,
                floor=feasibility_floor,
            )
            y_labels.append(y_i * feas)
        y_arr = np.array(y_labels, dtype=float)

        # Stylized intervention cost: net_value = loss_avoided * phi - cost.
        # The inverse-distance proxy makes downstream interventions more costly;
        # it is not calibrated to real operating expenditure.
        net_unfloored = y_arr.copy()
        if cost_scale > 0:
            costs = compute_intervention_costs(
                dag, candidates, no_action_loss=no_action_loss, cost_scale=cost_scale
            )
            net_unfloored = y_arr - costs
            # Floor at 0: negative net-value means intervention is not worthwhile
            y_arr = np.maximum(net_unfloored, 0.0)

        if verbose:
            print(f"  ep{i}  inj@t={event.injection_time}  root={event.target_node}  "
                  f"no_action_loss={no_action_loss:.2f}  max_Y={y_arr.max():.2f}", flush=True)

        out.append(
            RankingDataPoint(
                episode_seed=ep_seed,
                candidates=list(candidates),
                feature_matrix=feature_matrix,
                y_labels=y_arr,
                true_root=event.target_node,
                no_action_loss=float(no_action_loss),
                net_labels_unfloored=net_unfloored,
            )
        )
    return out


def evaluate_ranker(
    ranker,
    test_data: list[RankingDataPoint],
    archetype: str,
    method_name: str,
) -> RankerEvalResult:
    """Run ranker on each test episode, aggregate Top-k / NDCG@5 / loss avoided."""
    top1s, top3s, top5s, ndcg5s, losses = [], [], [], [], []
    per_ep = []
    for dp in test_data:
        if hasattr(ranker, "rank_episode"):
            ranked = ranker.rank_episode(dp)
        else:
            ranked = ranker.rank(dp.feature_matrix, dp.candidates)
        rel = {
            c: float(y)
            for c, y in zip(dp.candidates, dp.y_labels, strict=True)
        }
        t1 = top_k_precision(ranked, dp.true_root, 1)
        t3 = top_k_precision(ranked, dp.true_root, 3)
        t5 = top_k_precision(ranked, dp.true_root, 5)
        ndc = ndcg_at_k(ranked, rel, 5)
        la = total_loss_avoided(ranked, rel, no_action_loss=dp.no_action_loss)
        top1s.append(t1); top3s.append(t3); top5s.append(t5); ndcg5s.append(ndc); losses.append(la)
        per_ep.append({
            "episode_seed": dp.episode_seed,
            "true_root": dp.true_root,
            "ranked": ranked,
            "top1": t1, "top3": t3, "top5": t5, "ndcg5": ndc, "loss_avoided": la,
        })
    return RankerEvalResult(
        archetype=archetype,
        method=method_name,
        n_episodes=len(test_data),
        top1=float(np.mean(top1s)) if top1s else 0.0,
        top3=float(np.mean(top3s)) if top3s else 0.0,
        top5=float(np.mean(top5s)) if top5s else 0.0,
        ndcg5=float(np.mean(ndcg5s)) if ndcg5s else 0.0,
        loss_avoided_mean=float(np.mean(losses)) if losses else 0.0,
        loss_avoided_std=float(np.std(losses)) if losses else 0.0,
        per_episode=per_ep,
    )


def train_lambdamart(train_data: list[RankingDataPoint], **kwargs):
    from .lambdamart import LambdaMARTRanker

    fm = [dp.feature_matrix for dp in train_data if dp.feature_matrix.size > 0]
    ys = [dp.y_labels for dp in train_data if dp.feature_matrix.size > 0]
    ranker = LambdaMARTRanker(**kwargs)
    ranker.fit(fm, ys)
    return ranker
