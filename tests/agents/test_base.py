"""Tests for orchestrator.agents.base."""

from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator.agents.base import DEFAULT_MAX_STEPS, BaseAgent
from orchestrator.llm.client import FallbackLLMClient
from orchestrator.llm.mock import MockProvider, make_tool_call_response
from orchestrator.llm.models import ToolCall
from orchestrator.tools import create_default_registry


def test_agent_returns_direct_answer_without_tools() -> None:
    mock = MockProvider(["Direct final answer."], name="mock")
    agent = BaseAgent(llm_client=FallbackLLMClient([mock]))

    result = agent.run("Say hello")
    assert result.status == "completed"
    assert result.output == "Direct final answer."
    assert len(result.steps) == 1
    assert result.total_tokens == 15


def test_agent_calls_tools_and_completes(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    registry = create_default_registry(workspace_dir=workspace)
    mock = MockProvider(
        [
            make_tool_call_response(
                [ToolCall(id="c1", name="calculator", arguments={"expression": "6 * 7"})],
                content="Let me calculate that.",
            ),
            make_tool_call_response(
                [
                    ToolCall(
                        id="c2",
                        name="write_file",
                        arguments={"path": "ans.txt", "content": "42"},
                    )
                ]
            ),
            "Calculated 42 and saved it to workspace/ans.txt.",
        ],
        name="mock",
    )

    agent = BaseAgent(llm_client=FallbackLLMClient([mock]), tool_registry=registry)
    result = agent.run("Compute 6*7 and save to ans.txt")

    assert result.status == "completed"
    assert result.output == "Calculated 42 and saved it to workspace/ans.txt."
    assert len(result.steps) == 3
    assert result.steps[0].tool_results[0].output == "42"
    assert result.steps[1].tool_results[0].ok is True
    assert (workspace / "ans.txt").read_text(encoding="utf-8") == "42"

    # Verify tool role message was appended with tool_call_id for the LLM
    second_call_messages = mock.calls[1].messages
    assert second_call_messages[-1].role == "tool"
    assert second_call_messages[-1].tool_call_id == "c1"
    assert second_call_messages[-1].content == "42"


def test_agent_recovers_from_blocked_workspace_access_without_crashing(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("do not read", encoding="utf-8")

    registry = create_default_registry(workspace_dir=workspace)
    mock = MockProvider(
        [
            make_tool_call_response(
                [ToolCall(id="c1", name="read_file", arguments={"path": "../secret.txt"})]
            ),
            "I cannot access files outside ./workspace.",
        ],
        name="mock",
    )

    agent = BaseAgent(llm_client=FallbackLLMClient([mock]), tool_registry=registry)
    result = agent.run("Read ../secret.txt")

    assert result.status == "completed"
    assert result.steps[0].tool_results[0].ok is False
    assert "Access denied" in (result.steps[0].tool_results[0].error or "")
    assert "cannot access" in result.output.lower()


def test_agent_stops_at_max_steps_default_8() -> None:
    assert DEFAULT_MAX_STEPS == 8
    looping_calls = [
        make_tool_call_response(
            [ToolCall(id=f"c{i}", name="calculator", arguments={"expression": "1+1"})]
        )
        for i in range(DEFAULT_MAX_STEPS)
    ]
    mock = MockProvider(looping_calls, name="mock")
    agent = BaseAgent(
        llm_client=FallbackLLMClient([mock]),
        tool_registry=create_default_registry(),
    )

    result = agent.run("Loop forever")
    assert result.status == "max_steps"
    assert len(result.steps) == 8
    assert "maximum step limit" in (result.error or "").lower()


def test_agent_rejects_invalid_max_steps() -> None:
    with pytest.raises(ValueError):
        BaseAgent(llm_client=FallbackLLMClient([MockProvider(["x"])]), max_steps=0)
