"""Tests for orchestrator.llm.gemini."""

from __future__ import annotations

import json

import httpx
import pytest

from orchestrator.llm.gemini import (
    DEFAULT_GEMINI_MODEL,
    SKIP_THOUGHT_SIGNATURE_VALIDATOR,
    GeminiProvider,
)
from orchestrator.llm.models import (
    LLMAuthError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTransientError,
    Message,
    ToolCall,
    ToolDefinition,
)


def _mock_client(handler: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(transport=handler)


def test_gemini_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMAuthError):
        GeminiProvider()


def test_gemini_default_and_env_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert GeminiProvider(api_key="test-key").model == "gemini-3.5-flash-lite"

    monkeypatch.setenv("GEMINI_MODEL", "")
    assert GeminiProvider(api_key="test-key").model == "gemini-3.5-flash-lite"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-custom-test")
    assert GeminiProvider(api_key="test-key").model == "gemini-custom-test"
    assert GeminiProvider(api_key="test-key", model="gemini-explicit").model == "gemini-explicit"


def test_gemini_generate_parses_text_tools_and_usage() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["header_key"] = request.headers.get("x-goog-api-key")
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Hello from Gemini"},
                                {"functionCall": {"name": "calc", "args": {"x": 2}}},
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 12,
                    "candidatesTokenCount": 8,
                    "totalTokenCount": 20,
                },
            },
        )

    provider = GeminiProvider(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        http_client=_mock_client(httpx.MockTransport(handler)),
    )
    resp = provider.generate(
        [
            Message(role="system", content="Be brief."),
            Message(role="user", content="Hi"),
            Message(role="assistant", content="Hello"),
            Message(role="tool", name="calc", content="4"),
        ],
        json_mode=True,
        max_tokens=100,
        tools=[ToolDefinition(name="calc", description="Math")],
    )

    assert captured["header_key"] == "test-key"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["systemInstruction"]["parts"][0]["text"] == "Be brief."
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["maxOutputTokens"] == 100
    assert body["tools"][0]["functionDeclarations"][0]["name"] == "calc"
    # Tool result should be serialized as a functionResponse part.
    assert body["contents"][-1]["parts"][0]["functionResponse"] == {
        "name": "calc",
        "response": {"result": "4"},
    }

    assert resp.provider == "gemini"
    assert resp.content == "Hello from Gemini"
    assert resp.usage.total_tokens == 20
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "calc"
    assert resp.tool_calls[0].arguments == {"x": 2}
    assert resp.tool_calls[0].thought_signature is None


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (401, LLMAuthError),
        (403, LLMAuthError),
        (429, LLMRateLimitError),
        (500, LLMTransientError),
        (503, LLMTransientError),
        (400, LLMProviderError),
    ],
)
def test_gemini_status_error_mapping(
    status_code: int,
    expected_exc: type[LLMProviderError],
) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(status_code, text="error body")
    )
    provider = GeminiProvider(api_key="k", http_client=_mock_client(transport))
    with pytest.raises(expected_exc):
        provider.generate([Message(role="user", content="hi")])


def test_gemini_preserves_and_replays_thought_signature() -> None:
    captured_bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode()))
        if len(captured_bodies) == 1:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "functionCall": {
                                            "name": "calculator",
                                            "args": {"expression": "2+2"},
                                        },
                                        "thoughtSignature": "sig-from-gemini-123",
                                    }
                                ]
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "4"}]}}]},
        )

    provider = GeminiProvider(api_key="k", http_client=_mock_client(httpx.MockTransport(handler)))
    first = provider.generate([Message(role="user", content="Compute 2+2")])
    assert first.tool_calls[0].thought_signature == "sig-from-gemini-123"

    second = provider.generate(
        [
            Message(role="user", content="Compute 2+2"),
            Message(role="assistant", content="", tool_calls=first.tool_calls),
            Message(role="tool", name="calculator", tool_call_id=first.tool_calls[0].id, content="4"),
        ]
    )
    assert second.content == "4"
    assert captured_bodies[1]["contents"][1] == {
        "role": "model",
        "parts": [
            {
                "functionCall": {"name": "calculator", "args": {"expression": "2+2"}},
                "thoughtSignature": "sig-from-gemini-123",
            }
        ],
    }


def test_gemini_uses_skip_validator_sentinel_for_unsigned_groq_tool_call() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "Done"}]}}]},
        )

    provider = GeminiProvider(api_key="k", http_client=_mock_client(httpx.MockTransport(handler)))
    resp = provider.generate(
        [
            Message(role="user", content="Compute 2+2"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="calculator", arguments={"expression": "2+2"})],
            ),
            Message(role="tool", name="calculator", tool_call_id="c1", content="4"),
        ]
    )

    body = captured["body"]
    assert isinstance(body, dict)
    assert body["contents"][1] == {
        "role": "model",
        "parts": [
            {
                "functionCall": {"name": "calculator", "args": {"expression": "2+2"}},
                "thoughtSignature": SKIP_THOUGHT_SIGNATURE_VALIDATOR,
            }
        ],
    }
    assert body["contents"][2] == {
        "role": "user",
        "parts": [{"functionResponse": {"name": "calculator", "response": {"result": "4"}}}],
    }
    assert resp.content == "Done"


def test_gemini_429_parses_retry_delay() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            429,
            json={
                "error": {
                    "code": 429,
                    "message": "quota exceeded",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": "4.5s",
                        }
                    ],
                }
            },
        )
    )
    provider = GeminiProvider(api_key="k", http_client=_mock_client(transport))
    with pytest.raises(LLMRateLimitError) as exc_info:
        provider.generate([Message(role="user", content="hi")])
    assert exc_info.value.retry_after == 4.5


def test_gemini_timeout_maps_to_transient_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    provider = GeminiProvider(api_key="k", http_client=_mock_client(httpx.MockTransport(handler)))
    with pytest.raises(LLMTransientError):
        provider.generate([Message(role="user", content="hi")])
