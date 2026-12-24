"""Public API for the orchestrator LLM client package."""

from orchestrator.llm.base import LLMClient, LLMProvider
from orchestrator.llm.client import (
    FallbackLLMClient,
    RetryConfig,
    bind_trace_callback,
    create_default_client,
    load_env_file,
)
from orchestrator.llm.gemini import GeminiProvider
from orchestrator.llm.groq import GroqProvider
from orchestrator.llm.logging import TokenLogEntry, TokenLogger
from orchestrator.llm.mock import MockProvider, RecordedCall, make_json_mock, make_tool_call_response
from orchestrator.llm.models import (
    LLMAuthError,
    LLMExhaustedError,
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

__all__ = [
    "FallbackLLMClient",
    "GeminiProvider",
    "GroqProvider",
    "LLMAuthError",
    "LLMClient",
    "LLMExhaustedError",
    "LLMProvider",
    "LLMProviderError",
    "LLMRateLimitError",
    "LLMResponse",
    "LLMToolUseError",
    "LLMTransientError",
    "Message",
    "MockProvider",
    "RecordedCall",
    "RetryConfig",
    "TokenLogEntry",
    "TokenLogger",
    "TokenUsage",
    "ToolCall",
    "ToolDefinition",
    "bind_trace_callback",
    "create_default_client",
    "load_env_file",
    "make_json_mock",
    "make_tool_call_response",
]
