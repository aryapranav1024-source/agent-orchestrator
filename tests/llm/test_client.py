"""Tests for orchestrator.llm.client."""

from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator.llm.client import (
    FallbackLLMClient,
    RetryConfig,
    create_default_client,
    load_env_file,
)
from orchestrator.llm.logging import TokenLogger
from orchestrator.llm.mock import MockProvider
from orchestrator.llm.models import (
    LLMAuthError,
    LLMExhaustedError,
    LLMRateLimitError,
    LLMTransientError,
    Message,
)


def test_retry_config_exponential_backoff_without_jitter() -> None:
    cfg = RetryConfig(base_delay=0.5, max_delay=2.0, backoff_factor=2.0, jitter=False)
    assert cfg.compute_delay(1) == 0.5
    assert cfg.compute_delay(2) == 1.0
    assert cfg.compute_delay(3) == 2.0
    assert cfg.compute_delay(4) == 2.0


def test_client_retries_then_succeeds_on_primary() -> None:
    sleeps: list[float] = []
    primary = MockProvider(
        [
            LLMTransientError("503", provider="gemini", status_code=503),
            "recovered",
        ],
        name="gemini",
    )
    fallback = MockProvider(["unused"], name="groq")
    token_logger = TokenLogger()

    client = FallbackLLMClient(
        [primary, fallback],
        retry_config=RetryConfig(max_retries=2, base_delay=0.25, jitter=False),
        token_logger=token_logger,
        sleep_fn=sleeps.append,
    )
    resp = client.generate([Message(role="user", content="hi")])

    assert resp.content == "recovered"
    assert sleeps == [0.25]
    assert len(fallback.calls) == 0
    assert token_logger.entries[0].attempt == 2
    assert token_logger.entries[0].fallback_used is False


def test_client_429_waits_for_retry_after_then_falls_back() -> None:
    sleeps: list[float] = []
    gemini = MockProvider(
        [LLMRateLimitError("429", provider="gemini", retry_after=3.2)],
        name="gemini",
    )
    groq = MockProvider(["from groq"], name="groq")
    token_logger = TokenLogger()

    client = FallbackLLMClient(
        [gemini, groq],
        retry_config=RetryConfig(max_retries=3, base_delay=0.5, jitter=False),
        token_logger=token_logger,
        sleep_fn=sleeps.append,
    )
    resp = client.generate([Message(role="user", content="hi")])

    assert resp.provider == "groq"
    assert resp.content == "from groq"
    assert sleeps == [3.2]
    assert len(gemini.calls) == 1
    assert token_logger.entries[0].fallback_used is True


def test_client_falls_back_after_retry_exhaustion() -> None:
    sleeps: list[float] = []
    gemini = MockProvider(
        [
            LLMTransientError("503", provider="gemini", status_code=503),
            LLMTransientError("503", provider="gemini", status_code=503),
        ],
        name="gemini",
    )
    groq = MockProvider(["from groq"], name="groq")
    token_logger = TokenLogger()

    client = FallbackLLMClient(
        [gemini, groq],
        retry_config=RetryConfig(max_retries=1, base_delay=0.1, jitter=False),
        token_logger=token_logger,
        sleep_fn=sleeps.append,
    )
    resp = client.generate([Message(role="user", content="hi")])

    assert resp.provider == "groq"
    assert resp.content == "from groq"
    assert sleeps == [0.1]
    assert token_logger.entries[0].fallback_used is True


def test_client_skips_retries_on_auth_error_and_falls_back() -> None:
    sleeps: list[float] = []
    gemini = MockProvider([LLMAuthError("bad key", provider="gemini", status_code=401)], name="gemini")
    groq = MockProvider(["from groq"], name="groq")

    client = FallbackLLMClient(
        [gemini, groq],
        retry_config=RetryConfig(max_retries=3, base_delay=1.0, jitter=False),
        sleep_fn=sleeps.append,
    )
    resp = client.generate([Message(role="user", content="hi")])

    assert resp.provider == "groq"
    assert sleeps == []
    assert len(gemini.calls) == 1


def test_client_raises_exhausted_when_all_providers_fail() -> None:
    gemini = MockProvider([LLMTransientError("down", provider="gemini")], name="gemini")
    groq = MockProvider([LLMAuthError("bad", provider="groq")], name="groq")

    client = FallbackLLMClient(
        [gemini, groq],
        retry_config=RetryConfig(max_retries=0),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(LLMExhaustedError) as exc_info:
        client.generate([Message(role="user", content="hi")])

    assert len(exc_info.value.errors) == 2


def test_generate_json_parses_object_and_rejects_non_object() -> None:
    client_ok = FallbackLLMClient([MockProvider(['{"answer": 42}'])])
    assert client_ok.generate_json([Message(role="user", content="q")]) == {"answer": 42}

    client_bad = FallbackLLMClient([MockProvider(["[1, 2, 3]"])])
    with pytest.raises(ValueError):
        client_bad.generate_json([Message(role="user", content="q")])


def test_fallback_client_requires_at_least_one_provider() -> None:
    with pytest.raises(ValueError):
        FallbackLLMClient([])


def test_load_env_file_and_create_default_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=g-test\nGROQ_API_KEY=q-test\n", encoding="utf-8")

    assert load_env_file(env_file) is True
    client = create_default_client(env_path=env_file)
    assert [p.name for p in client.providers] == ["gemini", "groq"]


def test_create_default_client_raises_without_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    with pytest.raises(LLMAuthError):
        create_default_client(env_path=empty_env)
