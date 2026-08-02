"""Aggregate explanation metrics (§8.7)."""
from __future__ import annotations

from collections import Counter

from .parser import extract_causal_claims


def generation_consistency(
    samples: list[str],
    node_vocabulary: list[str],
) -> dict:
    """How often do multiple samples name the same top cause? Returns a 0-1 score
    where 1 = perfectly consistent across samples."""
    if len(samples) <= 1:
        return {"n_samples": len(samples), "score": 1.0, "top_causes": []}
    top_causes: list[str] = []
    for s in samples:
        claims = extract_causal_claims(s, node_vocabulary)
        if claims:
            top_causes.append(claims[0].cause)
        else:
            top_causes.append("(none)")
    counts = Counter(top_causes)
    most_common, freq = counts.most_common(1)[0]
    return {
        "n_samples": len(samples),
        "score": freq / len(samples),
        "top_causes": top_causes,
        "most_common": most_common,
    }
