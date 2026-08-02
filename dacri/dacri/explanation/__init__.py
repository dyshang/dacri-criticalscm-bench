"""Evidence-grounded explanation layer (§5.5, §8.7)."""

from .packet import EvidencePacket, InputRegime, build_packet
from .guard import (
    ValidationResult,
    apply_guard,
    deterministic_template,
    validate,
)
from .llm import (
    LLMClient,
    LLMGeneration,
    TokenUsage,
    AnthropicClient,
    DeepSeekClient,
    DummyClient,
    get_client,
)
from .parser import extract_causal_claims, faithfulness_score, hallucination_rate
from .rubric import actionability_score
from .metrics import generation_consistency

__all__ = [
    "EvidencePacket",
    "InputRegime",
    "build_packet",
    "ValidationResult",
    "apply_guard",
    "deterministic_template",
    "validate",
    "LLMClient",
    "LLMGeneration",
    "TokenUsage",
    "AnthropicClient",
    "DeepSeekClient",
    "DummyClient",
    "get_client",
    "extract_causal_claims",
    "faithfulness_score",
    "hallucination_rate",
    "actionability_score",
    "generation_consistency",
]
