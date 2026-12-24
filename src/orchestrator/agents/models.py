"""Data models describing agent execution steps and final results."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from orchestrator.llm.models import ToolCall
from orchestrator.tools.registry import ToolResult

AgentStatus = Literal["completed", "awaiting_approval", "rejected", "max_steps", "error"]


class AgentStep(BaseModel):
    """Trace record for a single think -> tool call -> observe iteration."""

    step: int
    thought: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    tool_durations_ms: list[float] = Field(default_factory=list)


class AgentResult(BaseModel):
    """Outcome returned after a BaseAgent run finishes."""

    output: str
    status: AgentStatus
    steps: list[AgentStep] = Field(default_factory=list)
    total_tokens: int = 0
    error: str | None = None
    pending_approval_id: int | None = None
