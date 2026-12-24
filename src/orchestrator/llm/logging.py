"""Token usage tracking and structured logging for LLM calls."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

from orchestrator.llm.models import LLMResponse

logger = logging.getLogger("orchestrator.llm.tokens")


@dataclass(frozen=True)
class TokenLogEntry:
    """Single logged LLM token usage record."""

    timestamp: datetime
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    attempt: int
    fallback_used: bool


@dataclass
class TokenLogger:
    """Accumulates and logs token usage across LLM requests."""

    entries: list[TokenLogEntry] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0

    def record(
        self,
        response: LLMResponse,
        *,
        attempt: int = 1,
        fallback_used: bool = False,
    ) -> TokenLogEntry:
        """Record token usage for a completed LLM response."""
        usage = response.usage
        total = usage.total_tokens or (usage.prompt_tokens + usage.completion_tokens)
        entry = TokenLogEntry(
            timestamp=datetime.now(timezone.utc),
            provider=response.provider,
            model=response.model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=total,
            latency_ms=response.latency_ms,
            attempt=attempt,
            fallback_used=fallback_used,
        )
        self.entries.append(entry)
        self.total_prompt_tokens += entry.prompt_tokens
        self.total_completion_tokens += entry.completion_tokens
        self.total_tokens += entry.total_tokens

        logger.info(
            "llm_usage provider=%s model=%s prompt_tokens=%d completion_tokens=%d "
            "total_tokens=%d latency_ms=%.1f attempt=%d fallback_used=%s",
            entry.provider,
            entry.model,
            entry.prompt_tokens,
            entry.completion_tokens,
            entry.total_tokens,
            entry.latency_ms,
            entry.attempt,
            entry.fallback_used,
        )
        return entry

    def summary(self) -> dict[str, int]:
        """Return aggregate token totals and call count."""
        return {
            "calls": len(self.entries),
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
        }

    def reset(self) -> None:
        """Clear recorded entries and cumulative totals."""
        self.entries.clear()
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_tokens = 0
