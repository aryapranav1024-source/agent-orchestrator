"""Tests for orchestrator.agents.models."""

from __future__ import annotations

from orchestrator.agents.models import AgentResult, AgentStep
from orchestrator.llm.models import ToolCall
from orchestrator.tools.registry import ToolResult


def test_agent_models_defaults_and_fields() -> None:
    step = AgentStep(
        step=1,
        thought="Calling calc",
        tool_calls=[ToolCall(id="1", name="calculator", arguments={"expression": "2+2"})],
        tool_results=[ToolResult(tool_name="calculator", ok=True, output="4")],
    )
    result = AgentResult(output="4", status="completed", steps=[step], total_tokens=20)
    assert result.status == "completed"
    assert result.steps[0].tool_results[0].output == "4"
    assert result.error is None
