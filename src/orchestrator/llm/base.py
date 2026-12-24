"""Protocols for LLM providers and clients."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from orchestrator.llm.models import LLMResponse, Message, ToolDefinition


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal contract implemented by every LLM provider adapter."""

    name: str
    model: str

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_mode: bool = False,
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        """Generate a response from the provider."""
        ...


@runtime_checkable
class LLMClient(Protocol):
    """Minimal contract implemented by high-level LLM clients."""

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_mode: bool = False,
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        """Generate a normalized response."""
        ...

    def generate_json(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Generate and parse a JSON object response."""
        ...
