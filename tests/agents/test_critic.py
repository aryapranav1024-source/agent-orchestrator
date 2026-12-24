"""Tests for orchestrator.agents.critic."""

from __future__ import annotations

import json
from pathlib import Path

from orchestrator.agents.critic import Critic
from orchestrator.core.models import TaskRecord
from orchestrator.llm.client import FallbackLLMClient
from orchestrator.llm.mock import MockProvider
from orchestrator.llm.models import ToolCall
from orchestrator.tools.registry import ToolResult


def _make_task(
    *,
    title: str = "Summarize",
    description: str = "Write a short summary.",
    acceptance_criteria: str = "Clear and accurate.",
) -> TaskRecord:
    return TaskRecord(
        run_id="r1",
        id="t1",
        title=title,
        description=description,
        role="worker",
        acceptance_criteria=acceptance_criteria,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )


def test_critic_pass_review() -> None:
    mock = MockProvider(
        [json.dumps({"passed": True, "score": 9, "feedback": "Meets all criteria."})],
        name="mock",
    )
    critic = Critic(FallbackLLMClient([mock]))
    review = critic.review(_make_task(), "Good summary.")

    assert review.passed is True
    assert review.verdict == "pass"
    assert review.score == 9
    assert "Meets all criteria" in review.feedback
    assert len(mock.calls) == 1


def test_critic_fail_review() -> None:
    mock = MockProvider(
        [json.dumps({"passed": False, "score": 3, "feedback": "Missing key facts."})],
        name="mock",
    )
    critic = Critic(FallbackLLMClient([mock]))
    review = critic.review(_make_task(), "Too vague.")

    assert review.passed is False
    assert review.verdict == "fail"
    assert review.score == 3
    assert "Missing key facts" in review.feedback


def test_critic_retries_once_on_invalid_json_then_succeeds() -> None:
    mock = MockProvider(
        [
            "not valid json at all",
            json.dumps({"passed": True, "score": 8, "feedback": "Looks good."}),
        ],
        name="mock",
    )
    critic = Critic(FallbackLLMClient([mock]))
    review = critic.review(_make_task(), "Solid output.")

    assert review.verdict == "pass"
    assert review.score == 8
    assert len(mock.calls) == 2


def test_critic_records_not_reviewed_when_json_stays_invalid() -> None:
    mock = MockProvider(["{broken", json.dumps({"wrong": "schema"})], name="mock")
    critic = Critic(FallbackLLMClient([mock]))
    review = critic.review(_make_task(), "Some output.")

    assert review.verdict == "not_reviewed"
    assert review.passed is True
    assert review.score == 0
    assert "not reviewed" in review.feedback.lower()
    assert len(mock.calls) == 2


def test_critic_checks_workspace_file_exists_for_file_saving_tasks(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    task = _make_task(
        title="Save report",
        description="Save the summary to workspace/report.txt",
        acceptance_criteria="report.txt exists",
    )
    mock = MockProvider(
        [json.dumps({"passed": True, "score": 9, "feedback": "File verified."})],
        name="mock",
    )
    critic = Critic(FallbackLLMClient([mock]), workspace_dir=workspace)

    # Missing file fails immediately without calling the LLM.
    missing_review = critic.review(task, "I saved report.txt")
    assert missing_review.verdict == "fail"
    assert missing_review.passed is False
    assert "report.txt" in missing_review.feedback
    assert len(mock.calls) == 0

    # Once file exists, critic proceeds to LLM review and passes.
    (workspace / "report.txt").write_text("hello", encoding="utf-8")
    ok_review = critic.review(
        task,
        "Saved report.txt",
        tool_calls=[
            ToolCall(id="c1", name="write_file", arguments={"path": "report.txt", "content": "hello"})
        ],
        tool_results=[
            ToolResult(
                tool_name="write_file",
                ok=True,
                output="Wrote 5 characters to workspace/report.txt",
            )
        ],
    )
    assert ok_review.verdict == "pass"
    assert ok_review.score == 9
    assert len(mock.calls) == 1
    critic_prompt = mock.calls[0].messages[-1].content
    assert "write_file" in critic_prompt
    assert "Wrote 5 characters to workspace/report.txt" in critic_prompt
    assert "VERIFIED: workspace/report.txt exists on disk (5 bytes)" in critic_prompt
    assert "written by a successful write_file call during this task" in critic_prompt


def test_critic_fails_if_file_existed_before_but_no_write_call_in_task(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "report.txt").write_text("stale content", encoding="utf-8")
    task = _make_task(
        title="Save report",
        description="Save the summary to workspace/report.txt",
        acceptance_criteria="report.txt exists",
    )
    mock = MockProvider([], name="mock")
    critic = Critic(FallbackLLMClient([mock]), workspace_dir=workspace)

    review = critic.review(task, "Done saving report.txt", tool_calls=[], tool_results=[])
    assert review.verdict == "fail"
    assert review.passed is False
    assert "NOT written by a successful write_file tool call during this task" in review.feedback
    assert len(mock.calls) == 0
