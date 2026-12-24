"""High-level LLM client with retries, exponential backoff, fallback, and token logging."""

from __future__ import annotations

import json
import logging
import random
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from orchestrator.llm.base import LLMProvider
from orchestrator.llm.gemini import GeminiProvider
from orchestrator.llm.groq import GroqProvider
from orchestrator.llm.logging import TokenLogger
from orchestrator.llm.models import (
    LLMAuthError,
    LLMExhaustedError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    Message,
    ToolDefinition,
)

logger = logging.getLogger("orchestrator.llm.client")

TraceEventCallback = Callable[[dict[str, Any]], None]
_TRACE_CONTEXT = threading.local()


@contextmanager
def bind_trace_callback(callback: TraceEventCallback | None) -> Iterator[None]:
    """Bind a trace event callback to the current thread for the duration of a block."""
    previous = getattr(_TRACE_CONTEXT, "callback", None)
    _TRACE_CONTEXT.callback = callback
    try:
        yield
    finally:
        _TRACE_CONTEXT.callback = previous


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class RetryConfig:
    """Controls retry count and exponential backoff delays."""

    max_retries: int = 3
    base_delay: float = 0.5
    max_delay: float = 8.0
    max_retry_after: float = 60.0
    backoff_factor: float = 2.0
    jitter: bool = True

    def compute_delay(self, attempt: int) -> float:
        """Compute backoff delay in seconds for a 1-indexed failed attempt."""
        delay = min(self.base_delay * (self.backoff_factor ** (attempt - 1)), self.max_delay)
        if self.jitter:
            delay *= random.uniform(0.5, 1.0)
        return delay


def load_env_file(path: str | Path = ".env") -> bool:
    """Load environment variables from a .env file without overriding existing ones."""
    return load_dotenv(dotenv_path=Path(path), override=False)


class FallbackLLMClient:
    """Executes LLM calls across ordered providers with retry and fallback."""

    def __init__(
        self,
        providers: list[LLMProvider],
        *,
        retry_config: RetryConfig | None = None,
        token_logger: TokenLogger | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        on_event: TraceEventCallback | None = None,
    ) -> None:
        if not providers:
            raise ValueError("FallbackLLMClient requires at least one provider.")
        self.providers = list(providers)
        self.retry_config = retry_config or RetryConfig()
        self.token_logger = token_logger or TokenLogger()
        self._sleep = sleep_fn
        self._on_event = on_event

    def _emit_event(self, event: dict[str, Any]) -> None:
        callback = getattr(_TRACE_CONTEXT, "callback", None) or self._on_event
        if callback is None:
            return
        try:
            callback(event)
        except Exception:
            logger.debug("Trace event callback failed.", exc_info=True)

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_mode: bool = False,
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        errors: list[tuple[str, Exception]] = []

        for provider_index, provider in enumerate(self.providers):
            fallback_used = provider_index > 0
            if fallback_used:
                prev_provider = self.providers[provider_index - 1].name
                self._emit_event(
                    {
                        "event_type": "fallback",
                        "name": f"{prev_provider} -> {provider.name}",
                        "status": "ok",
                        "started_at": _utc_now_iso(),
                        "duration_ms": 0.0,
                        "tokens": 0,
                        "summary": f"Falling back from {prev_provider} to {provider.name} ({provider.model}).",
                    }
                )
            for attempt in range(1, self.retry_config.max_retries + 2):
                call_started_at = _utc_now_iso()
                call_start = time.perf_counter()
                try:
                    response = provider.generate(
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        json_mode=json_mode,
                        tools=tools,
                    )
                    call_ms = (time.perf_counter() - call_start) * 1000.0
                    total_tokens = response.usage.total_tokens or (
                        response.usage.prompt_tokens + response.usage.completion_tokens
                    )
                    self.token_logger.record(
                        response,
                        attempt=attempt,
                        fallback_used=fallback_used,
                    )
                    self._emit_event(
                        {
                            "event_type": "model_call",
                            "name": f"{response.provider}/{response.model}",
                            "status": "ok",
                            "started_at": call_started_at,
                            "duration_ms": response.latency_ms or call_ms,
                            "tokens": total_tokens,
                            "summary": (
                                f"attempt={attempt} fallback={fallback_used} "
                                f"prompt={response.usage.prompt_tokens} "
                                f"completion={response.usage.completion_tokens} "
                                f"tool_calls={len(response.tool_calls)}"
                            ),
                        }
                    )
                    return response
                except LLMRateLimitError as exc:
                    call_ms = (time.perf_counter() - call_start) * 1000.0
                    errors.append((provider.name, exc))
                    delay = (
                        min(exc.retry_after, self.retry_config.max_retry_after)
                        if exc.retry_after is not None
                        else self.retry_config.compute_delay(1)
                    )
                    self._emit_event(
                        {
                            "event_type": "model_call",
                            "name": f"{provider.name}/{provider.model}",
                            "status": "error",
                            "started_at": call_started_at,
                            "duration_ms": call_ms,
                            "tokens": 0,
                            "summary": f"attempt={attempt} rate_limited (429): {exc}",
                        }
                    )
                    logger.warning(
                        "llm_rate_limited provider=%s delay=%.2fs fallback=True error=%s",
                        provider.name,
                        delay,
                        exc,
                    )
                    if delay > 0:
                        self._sleep(delay)
                    break
                except LLMProviderError as exc:
                    call_ms = (time.perf_counter() - call_start) * 1000.0
                    errors.append((provider.name, exc))
                    self._emit_event(
                        {
                            "event_type": "model_call",
                            "name": f"{provider.name}/{provider.model}",
                            "status": "error",
                            "started_at": call_started_at,
                            "duration_ms": call_ms,
                            "tokens": 0,
                            "summary": f"attempt={attempt} error: {exc}",
                        }
                    )
                    can_retry = exc.retryable and attempt <= self.retry_config.max_retries
                    if can_retry:
                        delay = self.retry_config.compute_delay(attempt)
                        self._emit_event(
                            {
                                "event_type": "retry",
                                "name": f"{provider.name}/{provider.model}",
                                "status": "retrying",
                                "started_at": _utc_now_iso(),
                                "duration_ms": delay * 1000.0,
                                "tokens": 0,
                                "summary": f"LLM retry attempt={attempt} delay={delay:.2f}s: {exc}",
                            }
                        )
                        logger.warning(
                            "llm_retry provider=%s attempt=%d delay=%.2fs error=%s",
                            provider.name,
                            attempt,
                            delay,
                            exc,
                        )
                        self._sleep(delay)
                        continue
                    logger.warning(
                        "llm_fallback_from provider=%s attempt=%d retryable=%s error=%s",
                        provider.name,
                        attempt,
                        exc.retryable,
                        exc,
                    )
                    break

        raise LLMExhaustedError(errors)

    def generate_json(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        response = self.generate(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        parsed = json.loads(response.content)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object from LLM, got {type(parsed).__name__}.")
        return parsed


def create_default_client(
    *,
    env_path: str | Path = ".env",
    retry_config: RetryConfig | None = None,
    token_logger: TokenLogger | None = None,
    timeout: float = 30.0,
) -> FallbackLLMClient:
    """Build a FallbackLLMClient using Gemini as primary and Groq as fallback."""
    load_env_file(env_path)
    providers: list[LLMProvider] = []

    for factory in (GeminiProvider, GroqProvider):
        try:
            providers.append(factory(timeout=timeout))
        except LLMAuthError:
            logger.warning("Skipping provider %s: API key not configured.", factory.name)

    if not providers:
        raise LLMAuthError(
            "No LLM API keys found. Set GEMINI_API_KEY and/or GROQ_API_KEY in .env.",
            provider="none",
        )

    return FallbackLLMClient(
        providers=providers,
        retry_config=retry_config,
        token_logger=token_logger,
    )
