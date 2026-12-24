"""Tests for orchestrator.core.engine."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from orchestrator.agents.models import AgentResult
from orchestrator.core.engine import Orchestrator
from orchestrator.core.models import OrchestratorConfig, TaskRecord, TaskSpec
from orchestrator.llm.client import FallbackLLMClient
from orchestrator.llm.mock import MockProvider
from orchestrator.state.store import SQLiteStateStore


class _FakeWorker:
    def __init__(self, fn) -> None:
        self._fn = fn

    def run(self, goal: str) -> AgentResult:
        return self._fn(goal)


def test_orchestrator_runs_dependencies_and_passes_outputs() -> None:
    plan_json = json.dumps(
        {
            "tasks": [
                {"id": "t1", "title": "First", "description": "Produce X", "depends_on": []},
                {"id": "t2", "title": "Second", "description": "Use X", "depends_on": ["t1"]},
            ]
        }
    )
    mock_llm = MockProvider([plan_json], name="mock")
    store = SQLiteStateStore(":memory:")
    seen_prompts: dict[str, str] = {}
    created_ids: list[str] = []

    def make_worker(task: TaskRecord) -> _FakeWorker:
        def _run(prompt: str) -> AgentResult:
            seen_prompts[task.id] = prompt
            return AgentResult(output=f"result-{task.id}", status="completed", total_tokens=10)

        return _FakeWorker(_run)

    orch = Orchestrator(
        llm_client=FallbackLLMClient([mock_llm]),
        state_store=store,
        worker_factory=make_worker,
    )
    run_record = orch.run(
        "Do X then use X",
        on_run_created=created_ids.append,
    )

    assert created_ids == [run_record.id]
    assert run_record.status == "completed"
    assert run_record.total_tokens == 20
    assert "result-t1" in seen_prompts["t2"]
    assert "result-t2" in (run_record.final_output or "")
    store.close()


def test_orchestrator_executes_parallel_up_to_max_2() -> None:
    plan_json = json.dumps(
        {
            "tasks": [
                {"id": "t1", "title": "A", "description": "a", "depends_on": []},
                {"id": "t2", "title": "B", "description": "b", "depends_on": []},
                {"id": "t3", "title": "C", "description": "c", "depends_on": []},
            ]
        }
    )
    mock_llm = MockProvider([plan_json], name="mock")
    store = SQLiteStateStore(":memory:")
    lock = threading.Lock()
    active = 0
    max_active = 0

    def make_worker(task: TaskRecord) -> _FakeWorker:
        def _run(prompt: str) -> AgentResult:
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.08)
            with lock:
                active -= 1
            return AgentResult(output=f"ok-{task.id}", status="completed")

        return _FakeWorker(_run)

    orch = Orchestrator(
        llm_client=FallbackLLMClient([mock_llm]),
        state_store=store,
        config=OrchestratorConfig(max_concurrency=2),
        worker_factory=make_worker,
    )
    run_record = orch.run("Parallel goal")

    assert run_record.status == "completed"
    assert max_active == 2
    store.close()


def test_orchestrator_retries_max_2_and_skips_dependents_on_failure() -> None:
    plan_json = json.dumps(
        {
            "tasks": [
                {"id": "t1", "title": "Fail", "description": "always fails", "depends_on": []},
                {"id": "t2", "title": "Dependent", "description": "needs t1", "depends_on": ["t1"]},
                {"id": "t3", "title": "Independent", "description": "runs alone", "depends_on": []},
            ]
        }
    )
    mock_llm = MockProvider([plan_json], name="mock")
    store = SQLiteStateStore(":memory:")
    attempts: dict[str, int] = {}

    def make_worker(task: TaskRecord) -> _FakeWorker:
        def _run(prompt: str) -> AgentResult:
            attempts[task.id] = attempts.get(task.id, 0) + 1
            if task.id == "t1":
                return AgentResult(output="", status="error", error="boom")
            return AgentResult(output=f"done-{task.id}", status="completed")

        return _FakeWorker(_run)

    orch = Orchestrator(
        llm_client=FallbackLLMClient([mock_llm]),
        state_store=store,
        config=OrchestratorConfig(max_task_retries=2),
        worker_factory=make_worker,
    )
    run_record = orch.run("Test failure propagation")

    tasks = {t.id: t for t in store.get_tasks(run_record.id)}
    assert run_record.status == "failed"
    assert attempts["t1"] == 3  # 1 initial + 2 retries
    assert tasks["t1"].status == "failed"
    assert tasks["t2"].status == "skipped"
    assert "t2" not in attempts
    assert tasks["t3"].status == "completed"
    store.close()


def test_orchestrator_enforces_task_timeout() -> None:
    plan_json = json.dumps(
        {
            "tasks": [
                {"id": "t1", "title": "Slow", "description": "sleeps", "depends_on": []},
            ]
        }
    )
    mock_llm = MockProvider([plan_json], name="mock")
    store = SQLiteStateStore(":memory:")

    def make_worker(task: TaskRecord) -> _FakeWorker:
        def _run(prompt: str) -> AgentResult:
            time.sleep(0.2)
            return AgentResult(output="too late", status="completed")

        return _FakeWorker(_run)

    orch = Orchestrator(
        llm_client=FallbackLLMClient([mock_llm]),
        state_store=store,
        config=OrchestratorConfig(task_timeout_seconds=0.05, max_task_retries=1),
        worker_factory=make_worker,
    )
    run_record = orch.run("Timeout test")

    tasks = {t.id: t for t in store.get_tasks(run_record.id)}
    assert run_record.status == "failed"
    assert tasks["t1"].status == "failed"
    assert "timed out" in (tasks["t1"].error or "").lower()
    store.close()


def test_orchestrator_resumes_failed_and_skipped_tasks_keeping_completed(tmp_path: Path) -> None:
    db_path = tmp_path / "resume_failed.db"
    store = SQLiteStateStore(db_path)
    store.create_run("run-xyz", "Resume failed goal", status="failed")
    store.save_tasks(
        "run-xyz",
        [
            TaskSpec(id="t1", title="Done", description="already finished"),
            TaskSpec(id="t2", title="Previously Failed", description="retry me", depends_on=["t1"]),
            TaskSpec(id="t3", title="Previously Skipped", description="needs t2", depends_on=["t2"]),
        ],
    )
    store.update_task("run-xyz", "t1", status="completed", attempt=1, output="cached-t1")
    store.update_task("run-xyz", "t2", status="failed", attempt=3, error="429 quota exceeded")
    store.update_task("run-xyz", "t3", status="skipped", attempt=0, error="Skipped because dependency failed")

    ran_tasks: list[str] = []
    seen_prompts: dict[str, str] = {}

    def make_worker(task: TaskRecord) -> _FakeWorker:
        def _run(prompt: str) -> AgentResult:
            ran_tasks.append(task.id)
            seen_prompts[task.id] = prompt
            return AgentResult(output=f"fresh-{task.id}", status="completed")

        return _FakeWorker(_run)

    orch = Orchestrator(
        llm_client=FallbackLLMClient([MockProvider([], name="unused")]),
        state_store=store,
        worker_factory=make_worker,
    )
    run_record = orch.resume("run-xyz")

    tasks = {t.id: t for t in store.get_tasks("run-xyz")}
    assert run_record.status == "completed"
    assert ran_tasks == ["t2", "t3"]
    assert tasks["t1"].output == "cached-t1"
    assert tasks["t2"].status == "completed"
    assert tasks["t2"].error is None
    assert tasks["t3"].status == "completed"
    assert "cached-t1" in seen_prompts["t2"]
    assert "fresh-t2" in seen_prompts["t3"]
    store.close()


def test_orchestrator_resumes_without_repeating_finished_tasks(tmp_path: Path) -> None:
    db_path = tmp_path / "resume.db"
    store = SQLiteStateStore(db_path)
    store.create_run("run-abc", "Resume goal", status="running")
    store.save_tasks(
        "run-abc",
        [
            TaskSpec(id="t1", title="Done", description="already finished"),
            TaskSpec(id="t2", title="Interrupted", description="was running", depends_on=["t1"]),
        ],
    )
    store.update_task("run-abc", "t1", status="completed", attempt=1, output="cached-t1")
    store.update_task("run-abc", "t2", status="running", attempt=0)

    ran_tasks: list[str] = []
    seen_prompts: dict[str, str] = {}

    def make_worker(task: TaskRecord) -> _FakeWorker:
        def _run(prompt: str) -> AgentResult:
            ran_tasks.append(task.id)
            seen_prompts[task.id] = prompt
            return AgentResult(output=f"fresh-{task.id}", status="completed")

        return _FakeWorker(_run)

    # Planner should NOT be called because tasks already exist in SQLite.
    orch = Orchestrator(
        llm_client=FallbackLLMClient([MockProvider([], name="unused")]),
        state_store=store,
        worker_factory=make_worker,
    )
    run_record = orch.resume("run-abc")

    assert run_record.status == "completed"
    assert ran_tasks == ["t2"]
    assert "cached-t1" in seen_prompts["t2"]
    store.close()
