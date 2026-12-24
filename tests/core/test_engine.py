"""Tests for orchestrator.core.engine."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from orchestrator.agents.models import AgentResult, AgentStep
from orchestrator.core.engine import Orchestrator
from orchestrator.core.models import OrchestratorConfig, TaskRecord, TaskSpec
from orchestrator.llm.client import FallbackLLMClient
from orchestrator.llm.mock import MockProvider
from orchestrator.llm.models import ToolCall
from orchestrator.state.store import SQLiteStateStore
from orchestrator.tools.registry import ToolResult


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
        config=OrchestratorConfig(enable_critic=False),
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
        config=OrchestratorConfig(max_concurrency=2, enable_critic=False),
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
        config=OrchestratorConfig(max_task_retries=2, enable_critic=False),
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
        config=OrchestratorConfig(task_timeout_seconds=0.05, max_task_retries=1, enable_critic=False),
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
        config=OrchestratorConfig(enable_critic=False),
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
        config=OrchestratorConfig(enable_critic=False),
        worker_factory=make_worker,
    )
    run_record = orch.resume("run-abc")

    assert run_record.status == "completed"
    assert ran_tasks == ["t2"]
    assert "cached-t1" in seen_prompts["t2"]
    store.close()


def test_orchestrator_critic_pass() -> None:
    plan_json = json.dumps(
        {"tasks": [{"id": "t1", "title": "Answer", "description": "Give 42"}]}
    )
    pass_json = json.dumps({"passed": True, "score": 10, "feedback": "Exact answer."})
    mock_llm = MockProvider([plan_json, pass_json], name="mock")
    store = SQLiteStateStore(":memory:")

    orch = Orchestrator(
        llm_client=FallbackLLMClient([mock_llm]),
        state_store=store,
        worker_factory=lambda t: _FakeWorker(
            lambda p: AgentResult(output="42", status="completed")
        ),
    )
    run_record = orch.run("Give 42")

    reviews = store.get_critiques(run_record.id, task_id="t1")
    assert run_record.status == "completed"
    assert len(reviews) == 1
    assert reviews[0].verdict == "pass"
    assert reviews[0].score == 10
    store.close()


def test_orchestrator_critic_fail_then_pass() -> None:
    plan_json = json.dumps(
        {"tasks": [{"id": "t1", "title": "Draft", "description": "Write summary"}]}
    )
    fail_json = json.dumps({"passed": False, "score": 3, "feedback": "Include numbers."})
    pass_json = json.dumps({"passed": True, "score": 9, "feedback": "Numbers included."})
    mock_llm = MockProvider([plan_json, fail_json, pass_json], name="mock")
    store = SQLiteStateStore(":memory:")
    prompts: list[str] = []

    def make_worker(task: TaskRecord) -> _FakeWorker:
        def _run(prompt: str) -> AgentResult:
            prompts.append(prompt)
            out = "Draft v1" if len(prompts) == 1 else "Draft v2 with numbers"
            return AgentResult(output=out, status="completed")

        return _FakeWorker(_run)

    orch = Orchestrator(
        llm_client=FallbackLLMClient([mock_llm]),
        state_store=store,
        worker_factory=make_worker,
    )
    run_record = orch.run("Write summary")

    tasks = {t.id: t for t in store.get_tasks(run_record.id)}
    reviews = store.get_critiques(run_record.id, task_id="t1")
    assert run_record.status == "completed"
    assert tasks["t1"].attempt == 2
    assert tasks["t1"].output == "Draft v2 with numbers"
    assert len(prompts) == 2
    assert "Include numbers." in prompts[1]
    assert [r.verdict for r in reviews] == ["fail", "pass"]
    store.close()


def test_orchestrator_critic_fail_every_time_stops_after_2_retries() -> None:
    plan_json = json.dumps(
        {
            "tasks": [
                {"id": "t1", "title": "Bad", "description": "Always wrong"},
                {"id": "t2", "title": "Next", "description": "Depends on t1", "depends_on": ["t1"]},
            ]
        }
    )
    fail_json = json.dumps({"passed": False, "score": 2, "feedback": "Still wrong."})
    mock_llm = MockProvider([plan_json, fail_json, fail_json, fail_json], name="mock")
    store = SQLiteStateStore(":memory:")
    worker_runs = 0

    def make_worker(task: TaskRecord) -> _FakeWorker:
        def _run(prompt: str) -> AgentResult:
            nonlocal worker_runs
            worker_runs += 1
            return AgentResult(output="bad output", status="completed")

        return _FakeWorker(_run)

    orch = Orchestrator(
        llm_client=FallbackLLMClient([mock_llm]),
        state_store=store,
        worker_factory=make_worker,
    )
    run_record = orch.run("Fail critic")

    tasks = {t.id: t for t in store.get_tasks(run_record.id)}
    reviews = store.get_critiques(run_record.id, task_id="t1")
    assert run_record.status == "failed"
    assert worker_runs == 3  # 1 initial + 2 critic retries
    assert tasks["t1"].status == "failed"
    assert tasks["t2"].status == "skipped"
    assert len(reviews) == 3
    assert all(r.verdict == "fail" for r in reviews)
    store.close()


def test_orchestrator_no_critic_skips_reviews() -> None:
    plan_json = json.dumps(
        {"tasks": [{"id": "t1", "title": "Quick", "description": "Skip critic"}]}
    )
    mock_llm = MockProvider([plan_json], name="mock")
    store = SQLiteStateStore(":memory:")

    orch = Orchestrator(
        llm_client=FallbackLLMClient([mock_llm]),
        state_store=store,
        config=OrchestratorConfig(enable_critic=False),
        worker_factory=lambda t: _FakeWorker(
            lambda p: AgentResult(output="done", status="completed")
        ),
    )
    run_record = orch.run("Quick goal")

    assert run_record.status == "completed"
    assert store.get_critiques(run_record.id) == []
    assert len(mock_llm.calls) == 1  # only planner called
    store.close()


def test_orchestrator_nudges_worker_when_file_task_skips_write_file(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    plan_json = json.dumps(
        {
            "tasks": [
                {
                    "id": "t1",
                    "title": "Save file",
                    "description": "Save the summary to eiffel.txt",
                    "acceptance_criteria": "eiffel.txt exists",
                }
            ]
        }
    )
    pass_json = json.dumps({"passed": True, "score": 9, "feedback": "Verified."})
    mock_llm = MockProvider([plan_json, pass_json], name="mock")
    store = SQLiteStateStore(":memory:")
    prompts: list[str] = []

    def make_worker(task: TaskRecord) -> _FakeWorker:
        def _run(prompt: str) -> AgentResult:
            prompts.append(prompt)
            if len(prompts) == 1:
                # Worker claims completion without calling write_file
                return AgentResult(output="Saved to eiffel.txt!", status="completed")
            # On retry, worker actually writes the file
            (workspace / "eiffel.txt").write_text("330 meters", encoding="utf-8")
            return AgentResult(
                output="Saved eiffel.txt with 330 meters.",
                status="completed",
                steps=[
                    AgentStep(
                        step=1,
                        tool_calls=[
                            ToolCall(
                                id="w1",
                                name="write_file",
                                arguments={"path": "eiffel.txt", "content": "330 meters"},
                            )
                        ],
                        tool_results=[
                            ToolResult(
                                tool_name="write_file",
                                ok=True,
                                output="Wrote 10 characters to workspace/eiffel.txt",
                            )
                        ],
                    )
                ],
            )

        return _FakeWorker(_run)

    orch = Orchestrator(
        llm_client=FallbackLLMClient([mock_llm]),
        state_store=store,
        workspace_dir=workspace,
        worker_factory=make_worker,
    )
    run_record = orch.run("Save eiffel.txt")

    assert run_record.status == "completed"
    assert len(prompts) == 2
    assert "must call the write_file tool" in prompts[1]
    # Critic prompt on attempt 2 includes real tool result and file verification
    critic_prompt = mock_llm.calls[1].messages[-1].content
    assert "Wrote 10 characters to workspace/eiffel.txt" in critic_prompt
    assert "VERIFIED: workspace/eiffel.txt exists on disk (10 bytes)" in critic_prompt
    store.close()
