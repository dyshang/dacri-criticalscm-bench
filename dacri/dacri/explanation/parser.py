"""Faithfulness parser: extract causal claims and check against evidence (§5.5, §8.7)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from dacri.bench import TemporalDAG

from .packet import EvidencePacket


@dataclass(frozen=True)
class CausalClaim:
    cause: str
    effect: str


def _normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", s.lower())


def extract_causal_claims(text: str, node_vocabulary: list[str]) -> list[CausalClaim]:
    """Rule-based extraction. Looks for KPI tokens connected by causal verbs."""
    vocab_norm = {_normalize(n): n for n in node_vocabulary}
    if not vocab_norm:
        return []

    # tokenize on word boundaries, keep underscores
    tokens_with_pos = list(re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", text))
    # find normalized tokens that match vocabulary
    matches = []
    for m in tokens_with_pos:
        norm = _normalize(m.group())
        if norm in vocab_norm:
            matches.append((m.start(), m.end(), vocab_norm[norm]))

    # check arrow connectors between any two adjacent matches
    claims: list[CausalClaim] = []
    for i in range(len(matches) - 1):
        s_end = matches[i][1]
        e_start = matches[i + 1][0]
        between = text[s_end:e_start].lower()
        if any(token in between for token in (
            "→", "->", "causes", "caused", "causing", "leads to", "led to",
            "drives", "propagates to", "feeds", "results in", "triggered",
            "produces", "yields"
        )):
            if matches[i][2] != matches[i + 1][2]:
                claims.append(CausalClaim(cause=matches[i][2], effect=matches[i + 1][2]))

    # also walk "path-like" listings: a → b → c (every adjacent pair is a claim)
    arrow_pattern = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:→|->)\s*([A-Za-z_][A-Za-z0-9_]*)")
    for m in arrow_pattern.finditer(text):
        c1, c2 = _normalize(m.group(1)), _normalize(m.group(2))
        if c1 in vocab_norm and c2 in vocab_norm and c1 != c2:
            claims.append(CausalClaim(vocab_norm[c1], vocab_norm[c2]))

    # dedupe
    seen = set()
    unique: list[CausalClaim] = []
    for c in claims:
        if (c.cause, c.effect) not in seen:
            seen.add((c.cause, c.effect))
            unique.append(c)
    return unique


def _supported_pairs(packet: EvidencePacket, true_dag: TemporalDAG | None = None) -> set[tuple[str, str]]:
    """Pairs (cause, effect) supported by the packet's structured evidence.
    Includes direct path edges and the (top_candidate -> flagged_kpi) end-points pair."""
    pairs: set[tuple[str, str]] = set()
    for e in packet.causal_path:
        pairs.add((e.src, e.dst))
    if packet.causal_path:
        pairs.add((packet.causal_path[0].src, packet.causal_path[-1].dst))
    pairs.add((packet.top_candidate, packet.flagged_kpi))
    return pairs


def faithfulness_score(
    text: str,
    packet: EvidencePacket,
    node_vocabulary: list[str],
) -> dict:
    """Fraction of extracted causal claims supported by the packet's structured evidence."""
    claims = extract_causal_claims(text, node_vocabulary)
    supported = _supported_pairs(packet)
    if not claims:
        return {"n_claims": 0, "n_supported": 0, "score": float("nan"), "unsupported": []}
    n_supported = sum(1 for c in claims if (c.cause, c.effect) in supported)
    unsupported = [(c.cause, c.effect) for c in claims if (c.cause, c.effect) not in supported]
    return {
        "n_claims": len(claims),
        "n_supported": n_supported,
        "score": n_supported / len(claims),
        "unsupported": unsupported,
    }


def hallucination_rate(
    text: str,
    packet: EvidencePacket,
    true_dag: TemporalDAG,
) -> dict:
    """Fraction of extracted claims that are not in the TRUE graph G(a) (counts ancestor → descendant as valid)."""
    claims = extract_causal_claims(text, node_vocabulary=list(true_dag.nodes))
    if not claims:
        return {"n_claims": 0, "n_hallucinated": 0, "rate": float("nan"), "hallucinated": []}
    halluc = []
    for c in claims:
        if c.cause not in true_dag.nodes or c.effect not in true_dag.nodes:
            halluc.append((c.cause, c.effect))
            continue
        if c.effect in true_dag.descendants(c.cause):
            continue
        halluc.append((c.cause, c.effect))
    return {
        "n_claims": len(claims),
        "n_hallucinated": len(halluc),
        "rate": len(halluc) / len(claims),
        "hallucinated": halluc,
    }
