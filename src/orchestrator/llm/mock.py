"""Deterministic mock LLM provider for unit tests and offline demos."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from orchestrator.llm.models import LLMResponse, Message, TokenUsage, ToolCall, ToolDefinition

MockItem = str | LLMResponse | Exception | Callable[[list[Message]], LLMResponse | str]


@dataclass(frozen=True)
class RecordedCall:
    """Captured arguments from a single MockProvider.generate invocation."""

    messages: list[Message]
    temperature: float
    max_tokens: int | None
    json_mode: bool
    tools: list[ToolDefinition] | None


class MockProvider:
    """Fake LLM provider that replays queued responses or exceptions."""

    def __init__(
        self,
        responses: Iterable[MockItem] | None = None,
        *,
        name: str = "mock",
        model: str = "mock-model",
        default_usage: TokenUsage | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self._default_usage = default_usage or TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        )
        self._queue: deque[MockItem] = deque(responses or [])
        self.calls: list[RecordedCall] = []

    def queue(self, item: MockItem) -> None:
        """Append another scripted response or exception."""
        self._queue.append(item)

    def _materialize(self, item: MockItem, messages: list[Message]) -> LLMResponse:
        if isinstance(item, Exception):
            raise item
        if callable(item):
            result = item(messages)
            if isinstance(result, LLMResponse):
                return result
            return self._wrap_text(result)
        if isinstance(item, LLMResponse):
            return item
        return self._wrap_text(item)

    def _wrap_text(self, text: str) -> LLMResponse:
        return LLMResponse(
            content=text,
            model=self.model,
            provider=self.name,
            usage=self._default_usage.model_copy(),
            latency_ms=1.0,
        )

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_mode: bool = False,
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        self.calls.append(
            RecordedCall(
                messages=list(messages),
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
                tools=list(tools) if tools is not None else None,
            )
        )
        if not self._queue:
            raise AssertionError(f"MockProvider '{self.name}' has no queued responses left.")
        item = self._queue.popleft()
        return self._materialize(item, messages)


def make_json_mock(payload: dict[str, Any], **kwargs: Any) -> MockProvider:
    """Convenience helper returning a MockProvider with a single JSON string."""
    import json

    return MockProvider([json.dumps(payload)], **kwargs)


def make_tool_call_response(
    tool_calls: list[ToolCall],
    *,
    content: str = "",
    provider: str = "mock",
    model: str = "mock-model",
    usage: TokenUsage | None = None,
) -> LLMResponse:
    """Build a mock LLMResponse requesting one or more tool calls."""
    return LLMResponse(
        content=content,
        model=model,
        provider=provider,
        usage=usage or TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        latency_ms=1.0,
        tool_calls=list(tool_calls),
    )
