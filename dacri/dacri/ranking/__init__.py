"""Decision-aware causal root-cause ranking (§5.3, §8.5, §8.6)."""

from .candidates import CandidateSet, build_candidate_set
from .features import CandidateFeatures, FEATURE_NAMES, extract_features
from .lambdamart import LambdaMARTRanker
from .baselines import (
    SeverityOnlyRanker,
    CorrelationOnlyRanker,
    EqualWeightRanker,
    HumanRuleRanker,
    ConstantBufferRanker,
    TrainSelectedStaticRanker,
    TrueRootRanker,
)
from .metrics import top_k_precision, ndcg_at_k, total_loss_avoided

__all__ = [
    "CandidateSet",
    "build_candidate_set",
    "CandidateFeatures",
    "FEATURE_NAMES",
    "extract_features",
    "LambdaMARTRanker",
    "SeverityOnlyRanker",
    "CorrelationOnlyRanker",
    "EqualWeightRanker",
    "HumanRuleRanker",
    "ConstantBufferRanker",
    "TrainSelectedStaticRanker",
    "TrueRootRanker",
    "top_k_precision",
    "ndcg_at_k",
    "total_loss_avoided",
]


def available_rankers() -> dict[str, type]:
    return {
        "lambdamart": LambdaMARTRanker,
        "severity_only": SeverityOnlyRanker,
        "correlation_only": CorrelationOnlyRanker,
        "equal_weight": EqualWeightRanker,
        "human_rule": HumanRuleRanker,
        "constant_buffer": ConstantBufferRanker,
        "train_selected_static": TrainSelectedStaticRanker,
        "true_root": TrueRootRanker,
    }
