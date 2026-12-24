"""Google Gemini REST API provider adapter."""

from __future__ import annotations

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
    LLMTransientError,
    Message,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
SKIP_THOUGHT_SIGNATURE_VALIDATOR = "skip_thought_signature_validator"


def _parse_gemini_retry_after(response: httpx.Response) -> float | None:
    """Extract suggested retry delay in seconds from Retry-After header or RetryInfo."""
    header = response.headers.get("retry-after")
    if header:
        try:
            value = float(header.strip())
            if value >= 0:
                return value
        except ValueError:
            pass
    try:
        data = response.json()
    except ValueError:
        return None
    details = (data.get("error") or {}).get("details") or []
    for item in details:
        if isinstance(item, dict) and item.get("retryDelay"):
            raw_delay = str(item["retryDelay"]).strip()
            if raw_delay.endswith("s"):
                raw_delay = raw_delay[:-1]
            try:
                value = float(raw_delay)
                if value >= 0:
                    return value
            except ValueError:
                continue
    return None


class GeminiProvider:
    """Calls the Gemini generateContent REST endpoint directly using httpx."""

    name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        timeout: float = 30.0,
        base_url: str = GEMINI_API_BASE,
        http_client: httpx.Client | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        if not resolved_key:
            raise LLMAuthError(
                "GEMINI_API_KEY is not set.",
                provider=self.name,
            )
        self._api_key = resolved_key
        self.model = model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        self.timeout = timeout
        self.base_url = base_url.rstrip("/")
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
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            elif msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for call in msg.tool_calls:
                    parts.append(
                        {
                            "functionCall": {
                                "name": call.name,
                                "args": call.arguments,
                            },
                            "thoughtSignature": (
                                call.thought_signature or SKIP_THOUGHT_SIGNATURE_VALIDATOR
                            ),
                        }
                    )
                if not parts:
                    parts.append({"text": ""})
                contents.append({"role": "model", "parts": parts})
            elif msg.role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": msg.name or "unknown",
                                    "response": {"result": msg.content},
                                }
                            }
                        ],
                    }
                )
            else:
                contents.append({"role": "user", "parts": [{"text": msg.content}]})

        generation_config: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            generation_config["maxOutputTokens"] = max_tokens
        if json_mode:
            generation_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_parts:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_parts)}]
            }
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.parameters_schema,
                        }
                        for tool in tools
                    ]
                }
            ]
        return payload

    def _parse_response(self, data: dict[str, Any], latency_ms: float) -> LLMResponse:
        candidates = data.get("candidates") or []
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        if candidates:
            parts = candidates[0].get("content", {}).get("parts") or []
            for part in parts:
                if "text" in part and part["text"] is not None:
                    text_parts.append(str(part["text"]))
                if "functionCall" in part:
                    fc = part["functionCall"]
                    args = fc.get("args")
                    sig = part.get("thoughtSignature")
                    tool_calls.append(
                        ToolCall(
                            id=str(fc.get("id") or uuid.uuid4().hex),
                            name=str(fc.get("name", "")),
                            arguments=args if isinstance(args, dict) else {},
                            thought_signature=str(sig) if sig else None,
                        )
                    )

        meta = data.get("usageMetadata") or {}
        prompt_tokens = int(meta.get("promptTokenCount", 0))
        completion_tokens = int(meta.get("candidatesTokenCount", 0))
        total_tokens = int(meta.get("totalTokenCount", prompt_tokens + completion_tokens))

        return LLMResponse(
            content="\n".join(text_parts),
            model=self.model,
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
                f"Gemini authentication failed ({status}): {detail}",
                provider=self.name,
                status_code=status,
            )
        if status == 429:
            retry_after = _parse_gemini_retry_after(response)
            raise LLMRateLimitError(
                f"Gemini rate limit hit (429): {detail}",
                provider=self.name,
                status_code=status,
                retry_after=retry_after,
            )
        if status >= 500:
            raise LLMTransientError(
                f"Gemini server error ({status}): {detail}",
                provider=self.name,
                status_code=status,
            )
        raise LLMProviderError(
            f"Gemini request failed ({status}): {detail}",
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
        url = f"{self.base_url}/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        payload = self._build_payload(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            tools=tools,
        )

        start = time.perf_counter()
        try:
            if self._http_client is not None:
                response = self._http_client.post(
                    url, headers=headers, json=payload, timeout=self.timeout
                )
            else:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMTransientError(
                f"Gemini request timed out: {exc}",
                provider=self.name,
            ) from exc
        except httpx.RequestError as exc:
            raise LLMTransientError(
                f"Gemini network error: {exc}",
                provider=self.name,
            ) from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        self._raise_for_status(response)
        return self._parse_response(response.json(), latency_ms)
