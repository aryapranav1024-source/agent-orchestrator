"""Tests for orchestrator.llm.base protocols."""

from __future__ import annotations

from orchestrator.llm.base import LLMClient, LLMProvider
from orchestrator.llm.client import FallbackLLMClient
from orchestrator.llm.mock import MockProvider


def test_mock_provider_satisfies_protocol() -> None:
    provider = MockProvider(["ok"])
    assert isinstance(provider, LLMProvider)


def test_fallback_client_satisfies_protocol() -> None:
    client = FallbackLLMClient([MockProvider(["ok"])])
    assert isinstance(client, LLMClient)
