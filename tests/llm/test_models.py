"""Tests for orchestrator.llm.models."""

from __future__ import annotations

from orchestrator.llm.models import (
    LLMAuthError,
    LLMExhaustedError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMTransientError,
    Message,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)


def test_message_and_response_defaults() -> None:
    msg = Message(role="user", content="hello")
    assert msg.name is None
    assert msg.tool_call_id is None

    resp = LLMResponse(content="hi", model="m", provider="p")
    assert resp.usage == TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    assert resp.tool_calls == []
    assert resp.latency_ms == 0.0


def test_tool_models() -> None:
    tool = ToolDefinition(name="calc", description="Evaluate math")
    assert tool.parameters_schema["type"] == "object"

    call = ToolCall(id="1", name="calc", arguments={"expr": "2+2"})
    assert call.arguments == {"expr": "2+2"}


def test_exception_retryable_flags() -> None:
    assert LLMProviderError("err", provider="x").retryable is False
    assert LLMAuthError("bad key", provider="gemini", status_code=401).retryable is False
    assert LLMRateLimitError("slow down", provider="gemini").retryable is True
    assert LLMTransientError("timeout", provider="groq", status_code=503).retryable is True


def test_exhausted_error_message() -> None:
    err = LLMExhaustedError(
        [
            ("gemini", LLMTransientError("503", provider="gemini", status_code=503)),
            ("groq", LLMAuthError("401", provider="groq", status_code=401)),
        ]
    )
    assert "gemini" in str(err)
    assert "groq" in str(err)
    assert len(err.errors) == 2
