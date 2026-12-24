"""Groq OpenAI-compatible REST API provider adapter."""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any

import httpx

from orchestrator.llm.models import (
    LLMAuthError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMToolUseError,
    LLMTransientError,
    Message,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_TOOL_USE_RETRIES = 2


def _parse_retry_after(response: httpx.Response) -> float | None:
    header = response.headers.get("retry-after")
    if not header:
        return None
    try:
        value = float(header.strip())
        return value if value >= 0 else None
    except ValueError:
        return None


class GroqProvider:
    """Calls the Groq chat completions REST endpoint directly using httpx."""

    name = "groq"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        timeout: float = 30.0,
        api_url: str = GROQ_API_URL,
        http_client: httpx.Client | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")
        if not resolved_key:
            raise LLMAuthError(
                "GROQ_API_KEY is not set.",
                provider=self.name,
            )
        self._api_key = resolved_key
        self.model = model or os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL
        self.timeout = timeout
        self.api_url = api_url
        self._http_client = http_client

    def _build_payload(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int | None,
        json_mode: bool,
        tools: list[ToolDefinition] | None,
    ) -> dict[str, Any]:
        serialized_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "assistant" and msg.tool_calls:
                item: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content if msg.content else None,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(call.arguments),
                            },
                        }
                        for call in msg.tool_calls
                    ],
                }
            else:
                item = {"role": msg.role, "content": msg.content}
            if msg.name:
                item["name"] = msg.name
            if msg.tool_call_id:
                item["tool_call_id"] = msg.tool_call_id
            serialized_messages.append(item)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": serialized_messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters_schema,
                    },
                }
                for tool in tools
            ]
        return payload

    def _parse_response(self, data: dict[str, Any], latency_ms: float) -> LLMResponse:
        choices = data.get("choices") or []
        content = ""
        tool_calls: list[ToolCall] = []

        if choices:
            message = choices[0].get("message") or {}
            content = str(message.get("content") or "")
            for raw_call in message.get("tool_calls") or []:
                fn = raw_call.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = {}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                tool_calls.append(
                    ToolCall(
                        id=str(raw_call.get("id") or uuid.uuid4().hex),
                        name=str(fn.get("name", "")),
                        arguments=parsed_args if isinstance(parsed_args, dict) else {},
                    )
                )

        usage_data = data.get("usage") or {}
        prompt_tokens = int(usage_data.get("prompt_tokens", 0))
        completion_tokens = int(usage_data.get("completion_tokens", 0))
        total_tokens = int(usage_data.get("total_tokens", prompt_tokens + completion_tokens))

        return LLMResponse(
            content=content,
            model=str(data.get("model") or self.model),
            provider=self.name,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
            latency_ms=latency_ms,
            tool_calls=tool_calls,
            raw=data,
        )

    def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code
        if 200 <= status < 300:
            return
        detail = response.text[:300]
        if status in (401, 403):
            raise LLMAuthError(
                f"Groq authentication failed ({status}): {detail}",
                provider=self.name,
                status_code=status,
            )
        if status == 429:
            retry_after = _parse_retry_after(response)
            raise LLMRateLimitError(
                f"Groq rate limit hit (429): {detail}",
                provider=self.name,
                status_code=status,
                retry_after=retry_after,
            )
        if status == 400:
            try:
                err_obj = (response.json() or {}).get("error") or {}
            except ValueError:
                err_obj = {}
            if err_obj.get("code") == "tool_use_failed":
                raise LLMToolUseError(
                    f"Groq tool_use_failed (400): {err_obj.get('message', detail)}",
                    provider=self.name,
                    status_code=status,
                    failed_generation=err_obj.get("failed_generation"),
                )
        if status >= 500:
            raise LLMTransientError(
                f"Groq server error ({status}): {detail}",
                provider=self.name,
                status_code=status,
            )
        raise LLMProviderError(
            f"Groq request failed ({status}): {detail}",
            provider=self.name,
            status_code=status,
            retryable=False,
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
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        working_messages = list(messages)

        for attempt in range(MAX_TOOL_USE_RETRIES + 1):
            payload = self._build_payload(
                working_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
                tools=tools,
            )

            start = time.perf_counter()
            try:
                if self._http_client is not None:
                    response = self._http_client.post(
                        self.api_url, headers=headers, json=payload, timeout=self.timeout
                    )
                else:
                    with httpx.Client(timeout=self.timeout) as client:
                        response = client.post(self.api_url, headers=headers, json=payload)
            except httpx.TimeoutException as exc:
                raise LLMTransientError(
                    f"Groq request timed out: {exc}",
                    provider=self.name,
                ) from exc
            except httpx.RequestError as exc:
                raise LLMTransientError(
                    f"Groq network error: {exc}",
                    provider=self.name,
                ) from exc

            latency_ms = (time.perf_counter() - start) * 1000.0
            try:
                self._raise_for_status(response)
            except LLMToolUseError as exc:
                if attempt >= MAX_TOOL_USE_RETRIES:
                    raise
                failed_hint = (
                    f" Invalid output was: {exc.failed_generation}."
                    if exc.failed_generation
                    else ""
                )
                working_messages.append(
                    Message(
                        role="user",
                        content=(
                            "Your previous tool call failed validation (tool_use_failed)."
                            f"{failed_hint} "
                            "Call the tool using valid structured JSON matching the exact schema, "
                            "including all required arguments (for example, 'query' for web_search)."
                        ),
                    )
                )
                continue
            return self._parse_response(response.json(), latency_ms)

        raise LLMToolUseError("Groq tool_use_failed retries exhausted.", provider=self.name)
