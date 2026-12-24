"""Tests for human-in-the-loop file write approvals."""

from __future__ import annotations

import json
import time
from pathlib import Path

from orchestrator.core.engine import Orchestrator
from orchestrator.core.models import OrchestratorConfig
from orchestrator.llm.client import FallbackLLMClient
from orchestrator.llm.mock import MockProvider, make_tool_call_response
from orchestrator.llm.models import ToolCall
from orchestrator.state.store import SQLiteStateStore
from orchestrator.tools import create_default_registry


def test_approval_pauses_does_not_timeout_and_writes_exact_content(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    store = SQLiteStateStore(":memory:")
    plan_json = json.dumps(
        {"tasks": [{"id": "t1", "title": "Save note", "description": "Save note.txt"}]}
    )
    mock_llm = MockProvider(
        [
            plan_json,
            make_tool_call_response(
                [
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "note.txt", "content": "exact approved text"},
                    )
                ]
            ),
            # After approval resumes the task, worker repeats write_file (cached) then completes.
            make_tool_call_response(
                [
                    ToolCall(
                        id="w2",
                        name="write_file",
                        arguments={"path": "note.txt", "content": "exact approved text"},
                    )
                ]
            ),
            "Saved note.txt successfully.",
        ],
        name="mock",
    )

    orch = Orchestrator(
        llm_client=FallbackLLMClient([mock_llm]),
        tool_registry=create_default_registry(workspace_dir=workspace),
        state_store=store,
        workspace_dir=workspace,
        config=OrchestratorConfig(task_timeout_seconds=0.1, enable_critic=False),
    )

    run_record = orch.run("Save note.txt")
    assert run_record.status == "awaiting_approval"
    assert not (workspace / "note.txt").exists()

    tasks = store.get_tasks(run_record.id)
    assert tasks[0].status == "awaiting_approval"

    pending = store.get_approvals(run_record.id, status="pending")
    assert len(pending) == 1
    assert pending[0].file_path == "note.txt"
    assert pending[0].content == "exact approved text"

    # Wait longer than task_timeout_seconds while paused for human approval.
    time.sleep(0.2)

    finished = orch.approve_write(run_record.id, pending[0].id)
    assert finished.status == "completed"
    assert (workspace / "note.txt").read_text(encoding="utf-8") == "exact approved text"

    updated_approval = store.get_approval(pending[0].id)
    assert updated_approval is not None
    assert updated_approval.status == "executed"
    store.close()


def test_reject_marks_task_failed_without_retrying_and_skips_dependents(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    store = SQLiteStateStore(":memory:")
    plan_json = json.dumps(
        {
            "tasks": [
                {"id": "t1", "title": "Save note", "description": "Save secret.txt"},
                {"id": "t2", "title": "Followup", "description": "Use secret.txt", "depends_on": ["t1"]},
            ]
        }
    )
    mock_llm = MockProvider(
        [
            plan_json,
            make_tool_call_response(
                [
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "secret.txt", "content": "nope"},
                    )
                ]
            ),
        ],
        name="mock",
    )

    orch = Orchestrator(
        llm_client=FallbackLLMClient([mock_llm]),
        tool_registry=create_default_registry(workspace_dir=workspace),
        state_store=store,
        workspace_dir=workspace,
        config=OrchestratorConfig(enable_critic=False, max_task_retries=2),
    )

    run_record = orch.run("Save secret.txt")
    assert run_record.status == "awaiting_approval"
    pending = store.get_approvals(run_record.id, status="pending")
    assert len(pending) == 1

    rejected = orch.reject_write(run_record.id, pending[0].id)
    assert rejected.status == "failed"
    assert not (workspace / "secret.txt").exists()

    tasks = {t.id: t for t in store.get_tasks(run_record.id)}
    assert tasks["t1"].status == "failed"
    assert tasks["t1"].attempt == 1  # no retry after rejection
    assert "rejected" in (tasks["t1"].error or "").lower()
    assert tasks["t2"].status == "skipped"

    updated_approval = store.get_approval(pending[0].id)
    assert updated_approval is not None
    assert updated_approval.status == "rejected"
    store.close()


def test_pending_approval_survives_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "restart.db"
    workspace = tmp_path / "workspace"
    plan_json = json.dumps(
        {"tasks": [{"id": "t1", "title": "Write", "description": "Save report.txt"}]}
    )

    # First process: starts run, pauses on file write, then exits (store closed).
    store_1 = SQLiteStateStore(db_path)
    llm_1 = MockProvider(
        [
            plan_json,
            make_tool_call_response(
                [
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "report.txt", "content": "persisted content"},
                    )
                ]
            ),
        ],
        name="mock",
    )
    orch_1 = Orchestrator(
        llm_client=FallbackLLMClient([llm_1]),
        tool_registry=create_default_registry(workspace_dir=workspace),
        state_store=store_1,
        workspace_dir=workspace,
        config=OrchestratorConfig(enable_critic=False),
    )
    run_1 = orch_1.run("Save report.txt")
    assert run_1.status == "awaiting_approval"
    assert not (workspace / "report.txt").exists()
    store_1.close()

    # Second process (simulated restart): opens same SQLite file, sees pending approval, approves it.
    store_2 = SQLiteStateStore(db_path)
    pending = store_2.get_approvals(run_1.id, status="pending")
    assert len(pending) == 1
    assert pending[0].file_path == "report.txt"
    assert pending[0].content == "persisted content"

    llm_2 = MockProvider(["Report saved after restart."], name="mock")
    orch_2 = Orchestrator(
        llm_client=FallbackLLMClient([llm_2]),
        tool_registry=create_default_registry(workspace_dir=workspace),
        state_store=store_2,
        workspace_dir=workspace,
        config=OrchestratorConfig(enable_critic=False),
    )
    finished = orch_2.approve_write(run_1.id, pending[0].id)
    assert finished.status == "completed"
    assert (workspace / "report.txt").read_text(encoding="utf-8") == "persisted content"
    store_2.close()


def test_interactive_approval_cli_callback(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    store = SQLiteStateStore(":memory:")
    plan_json = json.dumps(
        {"tasks": [{"id": "t1", "title": "Write", "description": "Save cli.txt"}]}
    )
    seen: list[tuple[str, str]] = []

    def approve_yes(rel_path: str, content: str) -> bool:
        seen.append((rel_path, content))
        return True

    llm_yes = MockProvider(
        [
            plan_json,
            make_tool_call_response(
                [
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "cli.txt", "content": "from cli"},
                    )
                ]
            ),
            "Done.",
        ],
        name="mock",
    )
    orch_yes = Orchestrator(
        llm_client=FallbackLLMClient([llm_yes]),
        tool_registry=create_default_registry(workspace_dir=workspace),
        state_store=store,
        workspace_dir=workspace,
        config=OrchestratorConfig(enable_critic=False),
        interactive_approval=approve_yes,
    )
    res_yes = orch_yes.run("Save cli.txt")
    assert res_yes.status == "completed"
    assert seen == [("cli.txt", "from cli")]
    assert (workspace / "cli.txt").read_text(encoding="utf-8") == "from cli"

    # Now test interactive reject: does not retry and does not overwrite/create file.
    llm_no = MockProvider(
        [
            plan_json,
            make_tool_call_response(
                [
                    ToolCall(
                        id="w2",
                        name="write_file",
                        arguments={"path": "blocked.txt", "content": "blocked"},
                    )
                ]
            ),
        ],
        name="mock",
    )
    orch_no = Orchestrator(
        llm_client=FallbackLLMClient([llm_no]),
        tool_registry=create_default_registry(workspace_dir=workspace),
        state_store=store,
        workspace_dir=workspace,
        config=OrchestratorConfig(enable_critic=False, max_task_retries=2),
        interactive_approval=lambda p, c: False,
    )
    res_no = orch_no.run("Save blocked.txt")
    assert res_no.status == "failed"
    assert not (workspace / "blocked.txt").exists()
    assert store.get_tasks(res_no.id)[0].attempt == 1
    store.close()
