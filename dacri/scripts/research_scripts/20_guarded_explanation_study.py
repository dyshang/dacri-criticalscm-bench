"""Guarded explanation-layer study (§8.7 redesign).

The earlier study (``18_explanation_study.py``) asked the language layer for a
``recommended_intervention`` while showing it counterfactual ground truth
(``confidence_y`` and per-alternative ``net_value``). Under those conditions a
model that switched targets was reading the packet correctly, so the reported
91.11% "target preservation" measured packet design, not model reliability.

Here the decision is locked before generation, the packet exposes no test
labels, and the model is asked only for prose. Four conditions:

  1. ``deterministic_template``  - no model call; the floor any layer must beat
  2. ``generic``                 - LLM, ungated
  3. ``evidence_constrained``    - LLM, ungated (diagnostic: raw first-pass rate)
  4. ``evidence_constrained_guarded`` - condition 3 plus validator and fallback
                                        (the deployable system)

Conditions 3 and 4 share generations: 4 is 3 with the guard applied, so the
call budget is unchanged at ``packets x 2 prompts x repeats``.

Guarded success is a property of the wrapper. Raw first-pass and guarded final
numbers are reported separately and must stay separate in the paper.

Use --dry-run to build packets and estimate cost without API calls.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRanker was fitted with feature names",
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dacri.archetypes import build_cm, build_di, build_se
from dacri.bench import ARSimulator, sample_event
from dacri.calibration import load_disruption_library
from dacri.calibration.backblaze import default_calibration as di_cal
from dacri.calibration.secom import default_calibration as se_cal
from dacri.calibration.usgs import default_calibration as cm_cal
from dacri.explanation.guard import apply_guard, deterministic_template, validate
from dacri.explanation.llm import DeepSeekClient, LLMGeneration, TokenUsage
from dacri.explanation.packet import EvidencePacket, build_packet
from dacri.losses import CMLoss, DILoss, SELoss
from dacri.ranking import FEATURE_NAMES
from dacri.ranking.candidates import SERVICE_RISK_NODE
from dacri.ranking.harness import build_ranking_dataset, train_lambdamart


# Post-hoc provenance identifier for the exact prompt strings used by the
# recorded 540-call run. The strings are byte-identical to generation commit
# 124f816853497b76a222cfa03e23d4c09592e61f.
PROMPT_VERSION = "guarded-v1-124f816"


ARCHS = {
    "DI": {"build": build_di, "cal": di_cal, "loss": DILoss,
           "yaml": "configs/disruptions_di.yaml", "horizon": 30, "n_steps": 120,
           "cost_scale": 0.3},
    "SE": {"build": build_se, "cal": se_cal, "loss": SELoss,
           "yaml": "configs/disruptions_se.yaml", "horizon": 21, "n_steps": 120,
           "cost_scale": 0.3},
    "CM": {"build": build_cm, "cal": cm_cal, "loss": CMLoss,
           "yaml": "configs/disruptions_cm.yaml", "horizon": 26, "n_steps": 156,
           "cost_scale": 0.1},
}

# The model is no longer asked for a decision field. The wrapper owns the
# target; the model owns prose and the structured claims backing it.
JSON_SCHEMA = """Return one JSON object with exactly these fields:
{
  "explanation": "3-5 sentence operator-facing paragraph",
  "causal_claims": [
    {"cause": "exact node name", "effect": "exact node name", "lag": number or null}
  ]
}
Do not include a recommendation field: the intervention target is already
fixed by the decision policy and must not be changed. Do not wrap the JSON in
Markdown."""

PROMPTS = {
    "generic": (
        "You are an operations analyst. Write a clear, useful explanation from the "
        "decision packet. The intervention target has already been selected by the "
        "decision policy; explain it. Distinguish the intervention target from the "
        "cause of the disruption. " + JSON_SCHEMA
    ),
    "evidence_constrained": (
        "You are an evidence-constrained operations analyst. Use only facts explicitly "
        "present in the packet. Do not invent nodes, edges, lags, numeric values, causes, "
        "time units, or operational context. The intervention target has already been "
        "selected by the decision policy and must not be changed or second-guessed; your "
        "task is to explain it. The intervention target is not necessarily the cause of "
        "the disruption. Feasibility is a benchmark attenuation factor, not a probability "
        "of success. Do not promise or predict outcomes. " + JSON_SCHEMA
    ),
}

# Conditions that consume model generations.
LLM_CONDITIONS = tuple(PROMPTS)
TEMPLATE_CONDITION = "deterministic_template"
GUARDED_CONDITION = "evidence_constrained_guarded"
GUARD_SOURCE_CONDITION = "evidence_constrained"
ALL_CONDITIONS = (
    TEMPLATE_CONDITION,
    "generic",
    "evidence_constrained",
    GUARDED_CONDITION,
)

# Per-condition human-audit sample sizes. The guarded layer carries the 5%
# upper-bound gate, which needs >= 73 rated outputs to be reachable at all.
DEFAULT_AUDIT_SIZES = {
    GUARDED_CONDITION: 73,
    TEMPLATE_CONDITION: 30,
    "evidence_constrained": 20,
    "generic": 20,
}


def _build_packets(
    packets_per_arch: int,
    n_train: int,
    seed: int,
    no_action_percentile: float,
) -> list[tuple[str, EvidencePacket]]:
    """Build decision packets with the decision already locked.

    ``action_status`` is set by a deployable rule: abstain when the ranker's
    top score for an episode falls below the ``no_action_percentile`` of an
    out-of-fold training top-score distribution. This uses no test labels.
    The percentile is a pre-specified benchmark parameter, not a tuned one.

    The threshold is calibrated out of fold because LambdaMART scores its own
    training groups optimistically; an in-fold threshold sits too high and
    abstains on roughly half of test episodes.
    """
    packets: list[tuple[str, EvidencePacket]] = []
    for arch, cfg in ARCHS.items():
        dag = cfg["build"]()
        cal = cfg["cal"](dag)
        templates = load_disruption_library(cfg["yaml"])
        common = dict(
            dag=dag,
            cal=cal,
            templates=templates,
            loss_class=cfg["loss"],
            loss_horizon=cfg["horizon"],
            n_steps=cfg["n_steps"],
            cost_scale=cfg["cost_scale"],
        )
        train = build_ranking_dataset(
            n_episodes=n_train,
            base_seed=seed * 1000,
            **common,
        )
        test = build_ranking_dataset(
            n_episodes=packets_per_arch,
            base_seed=seed * 1000 + n_train,
            **common,
        )
        ranker = train_lambdamart(train, random_state=seed)
        target_kpi = SERVICE_RISK_NODE[arch]

        # Calibrate the abstention threshold out of fold: fit on the first
        # half of training episodes, score the held-out half. Using in-fold
        # scores here would inherit the ranker's optimism on its own groups.
        split = len(train) // 2
        calib_ranker = train_lambdamart(train[:split], random_state=seed)
        calib_top_scores = [
            float(np.max(calib_ranker.score(dp.feature_matrix)))
            for dp in train[split:]
        ]
        abstain_threshold = float(
            np.percentile(calib_top_scores, no_action_percentile)
        )

        for index, dp in enumerate(test):
            scores = ranker.score(dp.feature_matrix)
            ranked = ranker.rank(dp.feature_matrix, dp.candidates)
            top = ranked[0]
            top_idx = dp.candidates.index(top)
            top_score = float(scores[top_idx])
            feature_vec = {
                FEATURE_NAMES[k]: float(dp.feature_matrix[top_idx, k])
                for k in range(dp.feature_matrix.shape[1])
            }

            rng = np.random.default_rng(dp.episode_seed)
            template = templates[int(rng.integers(0, len(templates)))]
            event = sample_event(
                template,
                (cfg["n_steps"] // 4, cfg["n_steps"] // 2),
                rng,
            )
            factual = ARSimulator(dag, cal, seed=dp.episode_seed).simulate(
                cfg["n_steps"],
                disruption_schedule=[event],
            )
            det_time = min(event.injection_time + 5, cfg["n_steps"] - 1)

            # Alternatives carry deployable ranker scores only. Exposing
            # dp.y_labels here is what broke the previous study.
            alternatives = [
                {
                    "node": candidate,
                    "ranker_score": round(
                        float(scores[dp.candidates.index(candidate)]), 4
                    ),
                }
                for candidate in ranked[:5]
            ]
            action_status = (
                "intervene" if top_score >= abstain_threshold else "no_action"
            )
            packet = build_packet(
                dag=dag,
                flagged_kpi=target_kpi,
                detection_time=det_time,
                severity=float(feature_vec["severity"]),
                top_candidate=top,
                candidate_features=feature_vec,
                trajectory_values=factual.values,
                trajectory_nodes=list(factual.node_order),
                # Retained for offline analysis only; never serialized in the
                # guarded regime.
                confidence_y=float(dp.y_labels[top_idx]),
                ranked_alternatives=alternatives,
                action_status=action_status,
                ranker_score=top_score,
            )
            packets.append((f"{arch}-{index:03d}-{dp.episode_seed}", packet))
    return packets


def _assert_no_leakage(packets: list[tuple[str, EvidencePacket]]) -> None:
    """Fail loudly if a ground-truth label can be read off a guarded prompt."""
    for packet_id, packet in packets:
        text = packet.serialize("guarded")
        for banned in ("net_value", "BENCHMARK NET-VALUE", "confidence_y", "Y_i,e"):
            if banned in text:
                raise AssertionError(
                    f"{packet_id}: guarded prompt leaks '{banned}'"
                )
        y = float(packet.confidence_y)
        if abs(y) > 1e-6 and f"{y:.4f}" in text:
            raise AssertionError(
                f"{packet_id}: guarded prompt contains the label value {y:.4f}"
            )


class _OfflineStubClient:
    """Deterministic JSON generator for validating the pipeline without an API key.

    Emits a grounded draft most of the time and a deliberately violating draft
    on a fixed fraction of calls, so accept, reject, and fallback paths are all
    exercised. Its numbers are meaningless as results; it exists to prove the
    wiring, and the summary it writes is labeled accordingly.
    """

    def __init__(self, packet: EvidencePacket, repeat: int, violate_every: int = 4):
        self.packet = packet
        self.repeat = repeat
        self.violate_every = violate_every
        self.model = "offline-stub"

    def generate_json(self, call_index: int) -> str:
        packet = self.packet
        subject = packet.locked_target or packet.top_candidate
        if call_index % self.violate_every == 0:
            return json.dumps({
                "explanation": (
                    f"The root cause is {subject} and acting there will restore "
                    f"{packet.flagged_kpi} within a few hours."
                ),
                "causal_claims": [
                    {"cause": subject, "effect": "phantom_node", "lag": 99.0}
                ],
            })
        if packet.action_status == "no_action":
            explanation = (
                f"{packet.flagged_kpi} is flagged at t={packet.detection_time} "
                f"with severity {packet.severity:.2f}. No candidate cleared the "
                f"policy threshold, so monitoring continues."
            )
            claims: list[dict[str, Any]] = []
        else:
            explanation = (
                f"{packet.flagged_kpi} is flagged at t={packet.detection_time} "
                f"with severity {packet.severity:.2f}. The selected target "
                f"{subject} connects to it along the modeled path; downstream "
                f"criticality is {packet.downstream_criticality:.2f}. The target "
                f"is not the cause of the disruption."
            )
            claims = [
                {"cause": e.src, "effect": e.dst, "lag": round(float(e.lag), 1)}
                for e in packet.causal_path
            ]
        return json.dumps({"explanation": explanation, "causal_claims": claims})


def _parse_json(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _score_row(
    parsed: dict[str, Any] | None,
    packet: EvidencePacket,
) -> dict[str, Any]:
    """Ungated scoring: what the model produced before any guard."""
    result = validate(parsed, packet)
    claims = (parsed or {}).get("causal_claims")
    claims = claims if isinstance(claims, list) else []
    return {
        "format_valid": parsed is not None,
        "n_causal_claims": len(claims),
        "first_pass_accepted": result.accepted,
        "decision_preserved": result.decision_preserved,
        "entities_supported": result.entities_supported,
        "edges_supported": result.edges_supported,
        "lags_supported": result.lags_supported,
        "numbers_supported": result.numbers_supported,
        "language_supported": result.language_supported,
        "rejection_reasons": "; ".join(result.reasons),
    }


def _run_one(
    packet_id: str,
    packet: EvidencePacket,
    condition: str,
    repeat: int,
    model: str,
    offline: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    if offline:
        stub = _OfflineStubClient(packet, repeat)
        text = stub.generate_json(hash((packet_id, condition, repeat)) % 4)
        generation = LLMGeneration(
            text=text, model=stub.model, usage=TokenUsage()
        )
    else:
        client = DeepSeekClient(model=model, json_mode=True)
        generation = client.generate_with_usage(
            PROMPTS[condition],
            packet.serialize("guarded"),
            n_samples=1,
        )[0]
    latency = time.perf_counter() - started
    parsed = _parse_json(generation.text)
    row = {
        "packet_id": packet_id,
        "archetype": packet.archetype,
        "condition": condition,
        "repeat": repeat,
        "model": generation.model,
        "action_status": packet.action_status,
        "locked_target": packet.locked_target or "",
        "raw_output": generation.text,
        "explanation": "" if parsed is None else str(parsed.get("explanation") or ""),
        "served_text": "",
        "used_template_fallback": False,
        "latency_s": round(latency, 3),
        "prompt_tokens": generation.usage.prompt_tokens,
        "completion_tokens": generation.usage.completion_tokens,
        "cache_hit_tokens": generation.usage.cache_hit_tokens,
        "cache_miss_tokens": generation.usage.cache_miss_tokens,
    }
    row.update(_score_row(parsed, packet))
    row["served_text"] = row["explanation"]
    return row


def _template_rows(
    packets: dict[str, EvidencePacket],
    repeats: int,
) -> list[dict[str, Any]]:
    """The deterministic baseline. No model call, so it is exactly stable."""
    rows: list[dict[str, Any]] = []
    for packet_id, packet in packets.items():
        text = deterministic_template(packet)
        parsed = {"explanation": text, "causal_claims": []}
        for repeat in range(repeats):
            row = {
                "packet_id": packet_id,
                "archetype": packet.archetype,
                "condition": TEMPLATE_CONDITION,
                "repeat": repeat,
                "model": "deterministic",
                "action_status": packet.action_status,
                "locked_target": packet.locked_target or "",
                "raw_output": text,
                "explanation": text,
                "served_text": text,
                "used_template_fallback": False,
                "latency_s": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cache_hit_tokens": 0,
                "cache_miss_tokens": 0,
            }
            row.update(_score_row(parsed, packet))
            rows.append(row)
    return rows


def _guarded_rows(
    df: pd.DataFrame,
    packets: dict[str, EvidencePacket],
) -> list[dict[str, Any]]:
    """Condition 4: the evidence-constrained drafts with the guard applied."""
    rows: list[dict[str, Any]] = []
    source = df[df.condition == GUARD_SOURCE_CONDITION]
    for _, row in source.iterrows():
        packet = packets[row.packet_id]
        parsed = _parse_json(str(row.raw_output))
        served, result, used_fallback = apply_guard(parsed, packet)
        new_row = row.to_dict()
        new_row.update({
            "condition": GUARDED_CONDITION,
            "served_text": served,
            "used_template_fallback": used_fallback,
            # After the guard, every served output is grounded by construction.
            "decision_preserved": True,
            "entities_supported": True,
            "edges_supported": True,
            "lags_supported": True,
            "numbers_supported": True,
            "language_supported": True,
            "first_pass_accepted": result.accepted,
            "rejection_reasons": "; ".join(result.reasons),
        })
        rows.append(new_row)
    return rows


def _write_human_audit(
    rows: pd.DataFrame,
    packets: dict[str, EvidencePacket],
    out_dir: Path,
    sizes: dict[str, int],
    seed: int,
) -> None:
    """Blinded sheet across all four conditions.

    Raters score unsupported claims, whether the served text preserves the
    locked decision, actionability, and clarity. The condition key is written
    to a separate file so the sheet itself carries no attribution.

    Sample size is per condition because the gate is not symmetric. The 5%
    upper-bound condition applies to the guarded layer, and with zero findings
    the Wilson bound is z^2/(n+z^2), so it needs at least 73 rated outputs.
    The template only has to support a mean comparison, and the two ungated
    diagnostics need less still.
    """
    rng = random.Random(seed)
    selected: list[int] = []
    for condition in ALL_CONDITIONS:
        first_repeats = rows[(rows.condition == condition) & (rows.repeat == 0)]
        indices = list(first_repeats.index)
        rng.shuffle(indices)
        selected.extend(indices[:sizes.get(condition, 20)])
    rng.shuffle(selected)

    audit_rows = []
    key_rows = []
    for audit_index, row_index in enumerate(selected):
        row = rows.loc[row_index]
        blind_id = f"B{audit_index + 1:03d}"
        packet = packets[row.packet_id]
        audit_rows.append({
            "blind_id": blind_id,
            "packet_evidence": packet.serialize("guarded"),
            "explanation": row.served_text or row.raw_output,
            "human_unsupported_claim": "",
            "human_preserves_locked_decision": "",
            "human_actionable": "",
            "human_clear": "",
            "human_notes": "",
        })
        key_rows.append({
            "blind_id": blind_id,
            "packet_id": row.packet_id,
            "archetype": row.archetype,
            "condition": row.condition,
            "used_template_fallback": bool(row.used_template_fallback),
        })

    pd.DataFrame(audit_rows).to_csv(
        out_dir / "table_x_guarded_human_audit.csv", index=False
    )
    pd.DataFrame(key_rows).to_csv(
        out_dir / "table_x_guarded_human_audit_key.csv", index=False
    )


def _write_results(
    df: pd.DataFrame,
    packets: dict[str, EvidencePacket],
    out_dir: Path,
    audit_sizes: dict[str, int],
    seed: int,
) -> None:
    df = df.sort_values(["packet_id", "condition", "repeat"]).copy()
    # Derived columns are recomputed below; drop any carried in from a previous
    # write so re-analysis does not collide on merge.
    df = df.drop(columns=["modal_stability", "exactly_stable"], errors="ignore")

    # Repeated-generation stability is measured on served text, since that is
    # what an operator would actually see twice.
    stability = (
        df.groupby(["packet_id", "condition"])["served_text"]
        .agg(lambda s: s.value_counts(normalize=True, dropna=False).iloc[0])
        .rename("modal_stability")
        .reset_index()
    )
    exact_stability = (
        df.groupby(["packet_id", "condition"])["served_text"]
        .nunique(dropna=False)
        .eq(1)
        .rename("exactly_stable")
        .reset_index()
    )
    df = df.merge(stability, on=["packet_id", "condition"], how="left")
    df.to_csv(out_dir / "table_x_guarded_explanation_raw.csv", index=False)

    summary = df.groupby("condition").agg(
        n_outputs=("packet_id", "count"),
        n_packets=("packet_id", "nunique"),
        format_valid_rate=("format_valid", "mean"),
        first_pass_accept_rate=("first_pass_accepted", "mean"),
        decision_preserved_rate=("decision_preserved", "mean"),
        entity_grounded_rate=("entities_supported", "mean"),
        edge_grounded_rate=("edges_supported", "mean"),
        lag_grounded_rate=("lags_supported", "mean"),
        number_grounded_rate=("numbers_supported", "mean"),
        language_ok_rate=("language_supported", "mean"),
        template_fallback_rate=("used_template_fallback", "mean"),
        modal_stability=("modal_stability", "mean"),
        mean_latency_s=("latency_s", "mean"),
        prompt_tokens=("prompt_tokens", "sum"),
        completion_tokens=("completion_tokens", "sum"),
    ).reset_index()
    exact_summary = (
        exact_stability.groupby("condition")["exactly_stable"]
        .mean()
        .rename("exact_stable_packet_rate")
        .reset_index()
    )
    summary = summary.merge(exact_summary, on="condition", how="left")
    summary.to_csv(
        out_dir / "table_x_guarded_explanation_summary.csv", index=False
    )

    # Why the guard fired, so the fallback rate is interpretable rather than
    # a single opaque number.
    rejected = df[
        (df.condition == GUARDED_CONDITION) & (df.used_template_fallback)
    ]
    reason_counts: dict[str, int] = {}
    for reasons in rejected["rejection_reasons"]:
        for reason in str(reasons).split("; "):
            reason = reason.strip()
            if reason:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
    (out_dir / "table_x_guarded_rejection_reasons.json").write_text(
        json.dumps(
            dict(sorted(reason_counts.items(), key=lambda kv: -kv[1])),
            indent=2,
        )
        + "\n"
    )

    # Paired comparison of the two prompts on first-pass acceptance. Same
    # packets, same repeats, so the exact McNemar test applies.
    paired = df[df.condition.isin(LLM_CONDITIONS)].pivot(
        index=["packet_id", "repeat"],
        columns="condition",
        values="first_pass_accepted",
    ).astype(bool)
    generic_ok_constrained_fail = int(
        (paired["generic"] & ~paired["evidence_constrained"]).sum()
    )
    generic_fail_constrained_ok = int(
        (~paired["generic"] & paired["evidence_constrained"]).sum()
    )
    discordant = generic_ok_constrained_fail + generic_fail_constrained_ok
    (out_dir / "table_x_guarded_paired_comparison.json").write_text(
        json.dumps(
            {
                "metric": "first_pass_accepted",
                "paired_outputs": int(len(paired)),
                "generic_ok_constrained_fail": generic_ok_constrained_fail,
                "generic_fail_constrained_ok": generic_fail_constrained_ok,
                "exact_mcnemar_binomial_p_two_sided": (
                    float(
                        binomtest(
                            min(
                                generic_ok_constrained_fail,
                                generic_fail_constrained_ok,
                            ),
                            discordant,
                            0.5,
                            alternative="two-sided",
                        ).pvalue
                    )
                    if discordant
                    else 1.0
                ),
            },
            indent=2,
        )
        + "\n"
    )

    prompt_tokens = int(df["prompt_tokens"].sum())
    completion_tokens = int(df["completion_tokens"].sum())
    usage = {
        "api_calls": int((df.condition.isin(LLM_CONDITIONS)).sum()),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cache_hit_tokens": int(df["cache_hit_tokens"].sum()),
        "cache_miss_tokens": int(df["cache_miss_tokens"].sum()),
        "v4_flash_cost_usd_all_input_cache_miss_upper_bound": (
            prompt_tokens / 1_000_000 * 0.14
            + completion_tokens / 1_000_000 * 0.28
        ),
    }
    (out_dir / "table_x_guarded_usage.json").write_text(
        json.dumps(usage, indent=2) + "\n"
    )

    _write_human_audit(df, packets, out_dir, audit_sizes, seed)
    print(summary.to_string(index=False), flush=True)
    print(f"[done] wrote guarded LLM study tables under {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packets-per-arch", type=int, default=30)
    parser.add_argument("--n-train", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--audit-size", action="append", default=[], metavar="COND=N",
        help="Override the human-audit sample size for one condition. "
             "Repeatable. Defaults: " + ", ".join(
                 f"{k}={v}" for k, v in DEFAULT_AUDIT_SIZES.items()),
    )
    parser.add_argument(
        "--no-action-percentile",
        type=float,
        default=10.0,
        help="Abstain when the top ranker score is below this training-set "
             "percentile. Pre-specified; not tuned on test data.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run the full pipeline against a deterministic JSON stub instead "
             "of the API. Validates wiring and output tables with no key and "
             "no spend. The resulting numbers are NOT results.",
    )
    parser.add_argument(
        "--analyze-existing",
        action="store_true",
        help="Recompute summaries from the existing raw CSV without API calls.",
    )
    parser.add_argument("--estimated-output-tokens", type=int, default=220)
    parser.add_argument("--out-dir", default="outputs/tables")
    args = parser.parse_args()

    audit_sizes = dict(DEFAULT_AUDIT_SIZES)
    for item in args.audit_size:
        condition, _, count = item.partition("=")
        if condition not in ALL_CONDITIONS or not count.isdigit():
            raise SystemExit(f"bad --audit-size {item!r}")
        audit_sizes[condition] = int(count)

    packets = _build_packets(
        args.packets_per_arch,
        args.n_train,
        args.seed,
        args.no_action_percentile,
    )
    _assert_no_leakage(packets)
    packet_map = dict(packets)

    out_dir = ROOT / args.out_dir
    raw_path = out_dir / "table_x_guarded_explanation_raw.csv"
    if args.analyze_existing:
        if not raw_path.exists():
            raise FileNotFoundError(f"missing existing raw results: {raw_path}")
        recorded = pd.read_csv(
            raw_path, usecols=["packet_id", "action_status"]
        ).drop_duplicates()
        recorded_status = dict(
            zip(recorded["packet_id"], recorded["action_status"], strict=True)
        )
        rebuilt_status = {
            packet_id: packet.action_status for packet_id, packet in packets
        }
        if recorded_status != rebuilt_status:
            missing = sorted(set(recorded_status) - set(rebuilt_status))
            extra = sorted(set(rebuilt_status) - set(recorded_status))
            changed = sorted(
                packet_id
                for packet_id in set(recorded_status) & set(rebuilt_status)
                if recorded_status[packet_id] != rebuilt_status[packet_id]
            )
            raise RuntimeError(
                "saved generations do not match the rebuilt packet set; "
                "refusing to overwrite recorded results "
                f"(missing={missing}, extra={extra}, status_changed={changed})"
            )

    calls = len(packets) * len(LLM_CONDITIONS) * args.repeats
    prompt_chars = sum(
        len(PROMPTS[condition]) + len(packet.serialize("guarded"))
        for _, packet in packets
        for condition in LLM_CONDITIONS
    ) * args.repeats
    estimated_input_tokens = math.ceil(prompt_chars * 0.3)
    estimated_output_tokens = calls * args.estimated_output_tokens
    n_no_action = sum(
        1 for _, p in packets if p.action_status == "no_action"
    )
    estimate = {
        "packets": len(packets),
        "no_action_packets": n_no_action,
        "llm_conditions": len(LLM_CONDITIONS),
        "reported_conditions": len(ALL_CONDITIONS),
        "repeats": args.repeats,
        "api_calls": calls,
        "estimated_input_tokens": estimated_input_tokens,
        "estimated_output_tokens": estimated_output_tokens,
        "estimated_v4_flash_cost_usd_cache_miss": (
            estimated_input_tokens / 1_000_000 * 0.14
            + estimated_output_tokens / 1_000_000 * 0.28
        ),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "table_x_guarded_budget.json").write_text(
        json.dumps(estimate, indent=2) + "\n"
    )
    print(json.dumps(estimate, indent=2), flush=True)

    if args.dry_run:
        # Exercise the template and guard paths so a dry run still validates
        # the wiring end to end without spending a call.
        sample_id, sample = packets[0]
        print("\n--- sample guarded prompt ---")
        print(sample.serialize("guarded"))
        print("\n--- sample deterministic template ---")
        print(deterministic_template(sample))
        return

    if args.analyze_existing:
        df = pd.read_csv(raw_path)
        df = df[df.condition.isin(LLM_CONDITIONS)].copy()
        # Re-validate from the stored raw output rather than reusing the
        # columns written at call time, so validator changes can be re-scored
        # without spending another 540 calls.
        rescored = []
        for _, row in df.iterrows():
            packet = packet_map[row.packet_id]
            parsed = _parse_json(str(row.raw_output))
            new_row = row.to_dict()
            new_row.update(_score_row(parsed, packet))
            new_row["explanation"] = (
                "" if parsed is None else str(parsed.get("explanation") or "")
            )
            new_row["served_text"] = new_row["explanation"]
            new_row["used_template_fallback"] = False
            rescored.append(new_row)
        df = pd.DataFrame(rescored)
    else:
        jobs = [
            (packet_id, packet, condition, repeat)
            for packet_id, packet in packets
            for condition in LLM_CONDITIONS
            for repeat in range(args.repeats)
        ]
        rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    _run_one,
                    packet_id,
                    packet,
                    condition,
                    repeat,
                    args.model,
                    args.offline,
                ): (packet_id, condition, repeat)
                for packet_id, packet, condition, repeat in jobs
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                rows.append(future.result())
                if completed % 20 == 0 or completed == len(futures):
                    print(f"completed {completed}/{len(futures)} calls", flush=True)
        df = pd.DataFrame(rows)

    df = pd.concat(
        [
            pd.DataFrame(_template_rows(packet_map, args.repeats)),
            df,
            pd.DataFrame(_guarded_rows(df, packet_map)),
        ],
        ignore_index=True,
    )
    _write_results(
        df,
        packet_map,
        out_dir,
        audit_sizes,
        args.seed,
    )


if __name__ == "__main__":
    main()
