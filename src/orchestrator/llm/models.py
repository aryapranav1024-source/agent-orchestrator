"""Data models and exception types for the LLM client layer."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

MessageRole = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    """A single chat message exchanged with an LLM provider."""

    role: MessageRole
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)


class ToolCall(BaseModel):
    """A structured tool invocation requested by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    thought_signature: str | None = None


class ToolDefinition(BaseModel):
    """Schema describing a tool exposed to an LLM provider."""

    name: str
    description: str
    parameters_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class TokenUsage(BaseModel):
    """Token consumption reported for a single LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMResponse(BaseModel):
    """Normalized response returned by every LLM provider."""

    content: str
    model: str
    provider: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    tool_calls: list[ToolCall] = Field(default_factory=list)
    raw: dict[str, Any] | None = None


class LLMProviderError(RuntimeError):
    """Base error raised when an LLM provider request fails."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after


class LLMAuthError(LLMProviderError):
    """Raised when provider credentials are missing or rejected."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=status_code,
            retryable=False,
        )


class LLMRateLimitError(LLMProviderError):
    """Raised when a provider responds with HTTP 429 rate limiting."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = 429,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=status_code,
            retryable=True,
            retry_after=retry_after,
        )


class LLMToolUseError(LLMProviderError):
    """Raised when a provider reports malformed tool calling (e.g. Groq tool_use_failed)."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = 400,
        failed_generation: str | None = None,
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=status_code,
            retryable=False,
        )
        self.failed_generation = failed_generation


class LLMTransientError(LLMProviderError):
    """Raised for temporary network, timeout, or 5xx provider errors."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=status_code,
            retryable=True,
        )


class LLMExhaustedError(RuntimeError):
    """Raised when all configured LLM providers fail."""

    def __init__(self, errors: list[tuple[str, Exception]]) -> None:
        self.errors = errors
        details = "; ".join(f"{name}: {exc}" for name, exc in errors)
        super().__init__(f"All LLM providers failed: {details}")
