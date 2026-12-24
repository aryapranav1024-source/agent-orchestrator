"""Tests for orchestrator.llm.logging."""

from __future__ import annotations

import logging

import pytest

from orchestrator.llm.logging import TokenLogger
from orchestrator.llm.models import LLMResponse, TokenUsage


def test_token_logger_accumulates_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    token_logger = TokenLogger()
    r1 = LLMResponse(
        content="a",
        model="gemini-3.5-flash-lite",
        provider="gemini",
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        latency_ms=12.3,
    )
    r2 = LLMResponse(
        content="b",
        model="openai/gpt-oss-120b",
        provider="groq",
        usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=0),
        latency_ms=25.0,
    )

    with caplog.at_level(logging.INFO, logger="orchestrator.llm.tokens"):
        e1 = token_logger.record(r1, attempt=1, fallback_used=False)
        e2 = token_logger.record(r2, attempt=2, fallback_used=True)

    assert e1.total_tokens == 15
    assert e2.total_tokens == 30  # computed from prompt + completion
    assert e2.fallback_used is True
    assert token_logger.summary() == {
        "calls": 2,
        "prompt_tokens": 30,
        "completion_tokens": 15,
        "total_tokens": 45,
    }
    assert "provider=gemini" in caplog.text
    assert "provider=groq" in caplog.text
    assert "fallback_used=True" in caplog.text

    token_logger.reset()
    assert token_logger.summary() == {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
