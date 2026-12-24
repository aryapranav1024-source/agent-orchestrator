"""High-level LLM client with retries, exponential backoff, fallback, and token logging."""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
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
    ) -> None:
        if not providers:
            raise ValueError("FallbackLLMClient requires at least one provider.")
        self.providers = list(providers)
        self.retry_config = retry_config or RetryConfig()
        self.token_logger = token_logger or TokenLogger()
        self._sleep = sleep_fn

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
            for attempt in range(1, self.retry_config.max_retries + 2):
                try:
                    response = provider.generate(
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        json_mode=json_mode,
                        tools=tools,
                    )
                    self.token_logger.record(
                        response,
                        attempt=attempt,
                        fallback_used=fallback_used,
                    )
                    return response
                except LLMRateLimitError as exc:
                    errors.append((provider.name, exc))
                    delay = (
                        min(exc.retry_after, self.retry_config.max_retry_after)
                        if exc.retry_after is not None
                        else self.retry_config.compute_delay(1)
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
                    errors.append((provider.name, exc))
                    can_retry = exc.retryable and attempt <= self.retry_config.max_retries
                    if can_retry:
                        delay = self.retry_config.compute_delay(attempt)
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
