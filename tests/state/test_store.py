"""Tests for orchestrator.state.store."""

from __future__ import annotations

from pathlib import Path

from orchestrator.core.models import CritiqueResult, OrchestratorConfig, TaskSpec
from orchestrator.state.store import SQLiteStateStore


def test_store_run_task_lifecycle_and_composite_keys(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    store = SQLiteStateStore(db_path)
    try:
        run1 = store.create_run("r1", "Goal 1", config=OrchestratorConfig(max_concurrency=2))
        run2 = store.create_run("r2", "Goal 2")
        assert run1.status == "pending"
        assert run2.id == "r2"

        store.save_tasks("r1", [TaskSpec(id="t1", title="One", description="d")])
        store.save_tasks("r2", [TaskSpec(id="t1", title="Other", description="d2")])

        store.update_task("r1", "t1", status="completed", attempt=1, output="done-1")
        store.update_task("r2", "t1", status="running", attempt=1)

        assert store.get_tasks("r1")[0].output == "done-1"
        assert store.get_tasks("r2")[0].status == "running"

        reset_count = store.reset_interrupted_tasks("r2")
        assert reset_count == 1
        assert store.get_tasks("r2")[0].status == "pending"
        assert store.get_tasks("r1")[0].status == "completed"

        store.add_tokens("r1", 42)
        store.add_tokens("r1", 8)
        updated_run = store.update_run("r1", status="completed", final_output="all done")
        assert updated_run.total_tokens == 50
        assert updated_run.final_output == "all done"
    finally:
        store.close()


def test_store_logs_messages_and_tool_calls() -> None:
    store = SQLiteStateStore(":memory:")
    try:
        store.create_run("r1", "Goal")
        store.log_message(
            "r1",
            task_id="t1",
            agent_role="worker",
            direction="assistant",
            content="hi",
            tokens=12,
        )
        store.log_tool_call(
            "r1",
            task_id="t1",
            tool_name="calculator",
            args={"expression": "2+2"},
            result="4",
            status="ok",
            duration_ms=1.5,
        )

        msgs = store.get_messages("r1", task_id="t1")
        assert len(msgs) == 1
        assert msgs[0]["content"] == "hi"

        calls = store.get_tool_calls("r1", task_id="t1")
        assert len(calls) == 1
        assert calls[0]["tool_name"] == "calculator"
        assert calls[0]["status"] == "ok"
    finally:
        store.close()


def test_store_saves_critiques_and_resets_critiquing_tasks() -> None:
    store = SQLiteStateStore(":memory:")
    try:
        store.create_run("r1", "Goal")
        store.save_tasks("r1", [TaskSpec(id="t1", title="One", description="d")])
        store.update_task("r1", "t1", status="critiquing", attempt=1)

        r1 = store.save_critique(
            "r1",
            "t1",
            1,
            CritiqueResult(passed=False, score=4, feedback="Needs more detail."),
        )
        r2 = store.save_critique(
            "r1",
            "t1",
            2,
            CritiqueResult(passed=True, score=0, verdict="not_reviewed", feedback="Not reviewed."),
        )
        assert r1.verdict == "fail"
        assert r2.verdict == "not_reviewed"

        reviews = store.get_critiques("r1", task_id="t1")
        assert len(reviews) == 2
        assert reviews[0].score == 4
        assert reviews[1].verdict == "not_reviewed"

        reset_count = store.reset_interrupted_tasks("r1")
        assert reset_count == 1
        assert store.get_tasks("r1")[0].status == "pending"
    finally:
        store.close()
