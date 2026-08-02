"""LLM client wrappers for the explanation layer (§5.5, §8.7)."""
from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass


SYSTEM_PROMPT = (
    "You are an operations-decision analyst writing concise, evidence-grounded "
    "explanations for supply-chain anomaly events. Output a single short paragraph "
    "(3-6 sentences) following this structure: (1) what was detected, (2) how the "
    "ranked intervention target connects to downstream risk, (3) the recommended "
    "intervention. The intervention target is not necessarily the root cause. "
    "Every causal claim you make MUST appear in the evidence below. Do not invent "
    "edges, nodes, lags, or numeric values. If the evidence is insufficient, say so "
    "rather than guessing."
)


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0


@dataclass(frozen=True)
class LLMGeneration:
    text: str
    model: str
    usage: TokenUsage


class LLMClient(ABC):
    name: str = "abstract"

    @abstractmethod
    def generate(self, system: str, user: str, n_samples: int = 1) -> list[str]:
        """Return a list of completions (length = n_samples)."""

    def generate_with_usage(
        self, system: str, user: str, n_samples: int = 1
    ) -> list[LLMGeneration]:
        return [
            LLMGeneration(text=text, model=getattr(self, "model", self.name), usage=TokenUsage())
            for text in self.generate(system, user, n_samples=n_samples)
        ]


class AnthropicClient(LLMClient):
    name = "claude"

    def __init__(self, model: str = "claude-opus-4-7", max_tokens: int = 400, api_key: str | None = None):
        from anthropic import Anthropic

        self.model = model
        self.max_tokens = max_tokens
        self._client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def generate(self, system: str, user: str, n_samples: int = 1) -> list[str]:
        return [
            generation.text
            for generation in self.generate_with_usage(system, user, n_samples=n_samples)
        ]

    def generate_with_usage(
        self, system: str, user: str, n_samples: int = 1
    ) -> list[LLMGeneration]:
        out: list[LLMGeneration] = []
        for _ in range(n_samples):
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            text = "".join(block.text for block in resp.content if block.type == "text")
            out.append(
                LLMGeneration(
                    text=text.strip(),
                    model=self.model,
                    usage=TokenUsage(
                        prompt_tokens=int(getattr(resp.usage, "input_tokens", 0)),
                        completion_tokens=int(getattr(resp.usage, "output_tokens", 0)),
                    ),
                )
            )
        return out


class DeepSeekClient(LLMClient):
    name = "deepseek"

    def __init__(
        self,
        model: str = "deepseek-v4-flash",
        max_tokens: int = 320,
        temperature: float = 0.2,
        api_key: str | None = None,
        json_mode: bool = False,
        timeout: float = 90.0,
        max_retries: int = 3,
    ) -> None:
        key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY is required for DeepSeek runs")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.api_key = key
        self.json_mode = json_mode
        self.timeout = timeout
        self.max_retries = max_retries

    def generate(self, system: str, user: str, n_samples: int = 1) -> list[str]:
        return [
            generation.text
            for generation in self.generate_with_usage(system, user, n_samples=n_samples)
        ]

    def generate_with_usage(
        self, system: str, user: str, n_samples: int = 1
    ) -> list[LLMGeneration]:
        import requests

        generations: list[LLMGeneration] = []
        for _ in range(n_samples):
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "thinking": {"type": "disabled"},
            }
            if self.json_mode:
                payload["response_format"] = {"type": "json_object"}

            last_error: Exception | None = None
            for attempt in range(self.max_retries):
                try:
                    response = requests.post(
                        "https://api.deepseek.com/chat/completions",
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                        timeout=self.timeout,
                    )
                    response.raise_for_status()
                    body = response.json()
                    usage = body.get("usage", {})
                    generations.append(
                        LLMGeneration(
                            text=(body["choices"][0]["message"].get("content") or "").strip(),
                            model=str(body.get("model", self.model)),
                            usage=TokenUsage(
                                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                                completion_tokens=int(usage.get("completion_tokens", 0)),
                                cache_hit_tokens=int(usage.get("prompt_cache_hit_tokens", 0)),
                                cache_miss_tokens=int(usage.get("prompt_cache_miss_tokens", 0)),
                            ),
                        )
                    )
                    break
                except (requests.RequestException, KeyError, ValueError) as exc:
                    last_error = exc
                    if attempt + 1 < self.max_retries:
                        time.sleep(2 ** attempt)
            else:
                raise RuntimeError(
                    f"DeepSeek request failed after {self.max_retries} attempts"
                ) from last_error
        return generations


class DummyClient(LLMClient):
    """Deterministic 'echo' LLM for tests / offline runs. Produces a template explanation
    that mentions the cause/target/lag fields verbatim, useful for parser smoke tests."""

    name = "dummy"

    def __init__(self, model: str = "dummy") -> None:
        self.model = model

    def generate(self, system: str, user: str, n_samples: int = 1) -> list[str]:
        candidate = self._extract_field(user, "TOP-RANKED INTERVENTION TARGET:")
        flagged = self._extract_field(user, "FLAGGED KPI:")
        if "→" in user:
            path_line = next((ln for ln in user.splitlines() if "→" in ln), "")
            path_text = path_line.split(":", 1)[-1].strip()
        else:
            path_text = f"{candidate} → {flagged}"

        prefix_variants = ["We detected an anomaly", "An anomaly was observed", "The system flagged a deviation"]
        out: list[str] = []
        for i in range(n_samples):
            prefix = prefix_variants[i % len(prefix_variants)]
            text = (
                f"{prefix} on {flagged}. The recommended intervention target is "
                f"{candidate}, connected to downstream risk along {path_text}. "
                f"We recommend stabilizing {candidate}; this does not identify it "
                f"as the root cause."
            )
            out.append(text)
        return out

    @staticmethod
    def _extract_field(text: str, marker: str) -> str:
        for line in text.splitlines():
            if line.startswith(marker):
                rest = line[len(marker):].strip()
                return rest.split()[0] if rest else "(unknown)"
        return "(unknown)"


def get_client(name: str = "claude", **kwargs) -> LLMClient:
    if name in ("claude", "anthropic"):
        return AnthropicClient(**kwargs)
    if name in ("deepseek", "deepseek-v4-flash", "deepseek-v4-pro"):
        if name != "deepseek":
            kwargs.setdefault("model", name)
        return DeepSeekClient(**kwargs)
    if name == "dummy":
        return DummyClient(**kwargs)
    raise KeyError(f"unknown client: {name}")
