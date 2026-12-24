"""Tests for orchestrator.llm.groq."""

from __future__ import annotations

import json

import httpx
import pytest

from orchestrator.llm.groq import DEFAULT_GROQ_MODEL, GroqProvider
from orchestrator.llm.models import (
    LLMAuthError,
    LLMProviderError,
    LLMRateLimitError,
    LLMToolUseError,
    LLMTransientError,
    Message,
    ToolCall,
    ToolDefinition,
)


def _mock_client(handler: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(transport=handler)


def test_groq_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMAuthError):
        GroqProvider()


def test_groq_default_and_env_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    assert DEFAULT_GROQ_MODEL == "openai/gpt-oss-120b"
    assert GroqProvider(api_key="test-key").model == "openai/gpt-oss-120b"

    monkeypatch.setenv("GROQ_MODEL", "")
    assert GroqProvider(api_key="test-key").model == "openai/gpt-oss-120b"

    monkeypatch.setenv("GROQ_MODEL", "groq-custom-test")
    assert GroqProvider(api_key="test-key").model == "groq-custom-test"
    assert GroqProvider(api_key="test-key", model="groq-explicit").model == "groq-explicit"


def test_groq_generate_parses_text_tools_and_usage() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-120b",
                "choices": [
                    {
                        "message": {
                            "content": "Hello from Groq",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {
                                        "name": "search",
                                        "arguments": '{"query": "weather"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 15,
                    "completion_tokens": 9,
                    "total_tokens": 24,
                },
            },
        )

    provider = GroqProvider(
        api_key="groq-test-key",
        http_client=_mock_client(httpx.MockTransport(handler)),
    )
    resp = provider.generate(
        [
            Message(role="system", content="Be helpful."),
            Message(role="user", content="Weather?"),
        ],
        json_mode=True,
        max_tokens=200,
        tools=[ToolDefinition(name="search", description="Search web")],
    )

    assert captured["auth"] == "Bearer groq-test-key"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == 200
    assert body["tools"][0]["function"]["name"] == "search"

    assert resp.provider == "groq"
    assert resp.content == "Hello from Groq"
    assert resp.usage.total_tokens == 24
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "call_1"
    assert resp.tool_calls[0].arguments == {"query": "weather"}


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (401, LLMAuthError),
        (403, LLMAuthError),
        (429, LLMRateLimitError),
        (500, LLMTransientError),
        (502, LLMTransientError),
        (400, LLMProviderError),
    ],
)
def test_groq_status_error_mapping(
    status_code: int,
    expected_exc: type[LLMProviderError],
) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(status_code, text="error body")
    )
    provider = GroqProvider(api_key="k", http_client=_mock_client(transport))
    with pytest.raises(expected_exc):
        provider.generate([Message(role="user", content="hi")])


def test_groq_serializes_assistant_tool_calls_and_tool_results() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "The answer is 4."}}]},
        )

    provider = GroqProvider(api_key="k", http_client=_mock_client(httpx.MockTransport(handler)))
    resp = provider.generate(
        [
            Message(role="user", content="Compute 2+2"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="call_42", name="calculator", arguments={"expression": "2+2"})],
            ),
            Message(role="tool", name="calculator", tool_call_id="call_42", content="4"),
        ]
    )

    body = captured["body"]
    assert isinstance(body, dict)
    assert body["messages"][1] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_42",
                "type": "function",
                "function": {"name": "calculator", "arguments": '{"expression": "2+2"}'},
            }
        ],
    }
    assert body["messages"][2] == {
        "role": "tool",
        "content": "4",
        "name": "calculator",
        "tool_call_id": "call_42",
    }
    assert resp.content == "The answer is 4."


def test_groq_tool_use_failed_retries_with_correction_up_to_2_times() -> None:
    calls: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content.decode()))
        if len(calls) < 3:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Failed to call a function.",
                        "type": "invalid_request_error",
                        "code": "tool_use_failed",
                        "failed_generation": "<function=web_search {}></function>",
                    }
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Recovered after correction"}}]},
        )

    provider = GroqProvider(api_key="k", http_client=_mock_client(httpx.MockTransport(handler)))
    resp = provider.generate([Message(role="user", content="Search Eiffel Tower")])

    assert resp.content == "Recovered after correction"
    assert len(calls) == 3  # 1 initial + 2 corrective retries
    last_msg = calls[-1]["messages"][-1]
    assert "tool_use_failed" in last_msg["content"]
    assert "query" in last_msg["content"]


def test_groq_tool_use_failed_exhausts_after_2_retries() -> None:
    count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal count
        count += 1
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "Failed to call a function.",
                    "type": "invalid_request_error",
                    "code": "tool_use_failed",
                    "failed_generation": "bad",
                }
            },
        )

    provider = GroqProvider(api_key="k", http_client=_mock_client(httpx.MockTransport(handler)))
    with pytest.raises(LLMToolUseError):
        provider.generate([Message(role="user", content="Search")])
    assert count == 3


def test_groq_429_parses_retry_after_header() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            429,
            headers={"retry-after": "3.5"},
            text="rate limited",
        )
    )
    provider = GroqProvider(api_key="k", http_client=_mock_client(transport))
    with pytest.raises(LLMRateLimitError) as exc_info:
        provider.generate([Message(role="user", content="hi")])
    assert exc_info.value.retry_after == 3.5


def test_groq_network_error_maps_to_transient_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection failed", request=request)

    provider = GroqProvider(api_key="k", http_client=_mock_client(httpx.MockTransport(handler)))
    with pytest.raises(LLMTransientError):
        provider.generate([Message(role="user", content="hi")])
