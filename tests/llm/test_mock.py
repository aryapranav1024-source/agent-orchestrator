"""Tests for orchestrator.llm.mock."""

from __future__ import annotations

import json

import pytest

from orchestrator.llm.mock import MockProvider, make_json_mock
from orchestrator.llm.models import LLMResponse, LLMTransientError, Message


def test_mock_provider_replays_responses_and_records_calls() -> None:
    mock = MockProvider(
        [
            "first",
            LLMResponse(content="second", model="m", provider="custom"),
            lambda msgs: f"echo:{msgs[-1].content}",
        ],
        name="fake",
        model="fake-1",
    )
    msgs = [Message(role="user", content="ping")]

    r1 = mock.generate(msgs, temperature=0.5)
    r2 = mock.generate(msgs, json_mode=True)
    r3 = mock.generate(msgs)

    assert r1.content == "first"
    assert r1.provider == "fake"
    assert r2.content == "second"
    assert r2.provider == "custom"
    assert r3.content == "echo:ping"
    assert len(mock.calls) == 3
    assert mock.calls[0].temperature == 0.5
    assert mock.calls[1].json_mode is True


def test_mock_provider_raises_queued_exception_and_exhaustion() -> None:
    mock = MockProvider([LLMTransientError("boom", provider="mock")])
    with pytest.raises(LLMTransientError):
        mock.generate([Message(role="user", content="x")])

    with pytest.raises(AssertionError):
        mock.generate([Message(role="user", content="y")])


def test_make_json_mock() -> None:
    mock = make_json_mock({"status": "ok"})
    resp = mock.generate([Message(role="user", content="check")])
    assert json.loads(resp.content) == {"status": "ok"}
