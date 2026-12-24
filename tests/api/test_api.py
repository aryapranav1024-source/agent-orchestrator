"""Tests for orchestrator.api.app FastAPI endpoints and dashboard."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from orchestrator.agents.models import AgentResult
from orchestrator.api.app import create_app
from orchestrator.core.engine import Orchestrator
from orchestrator.core.models import OrchestratorConfig, TaskRecord, TaskSpec
from orchestrator.llm.client import FallbackLLMClient
from orchestrator.llm.mock import MockProvider, make_tool_call_response
from orchestrator.llm.models import ToolCall
from orchestrator.state.store import SQLiteStateStore
from orchestrator.tools import create_default_registry


class _FakeWorker:
    def __init__(self, fn) -> None:
        self._fn = fn

    def run(self, goal: str) -> AgentResult:
        return self._fn(goal)


def _wait_for_status(client: TestClient, run_id: str, targets: set[str], timeout: float = 3.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        data = client.get(f"/runs/{run_id}").json()
        if data["status"] in targets:
            return data
        time.sleep(0.02)
    raise AssertionError(f"Run {run_id} did not reach {targets} within {timeout}s.")


def test_health_and_dashboard_html() -> None:
    store = SQLiteStateStore(":memory:")
    app = create_app(state_store=store)
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}

    page = client.get("/")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert "Agent Orchestrator" in page.text
    assert "Timeline" in page.text
    # Ensure model output is rendered strictly as plain text (no innerHTML).
    assert "innerHTML" not in page.text
    assert "textContent" in page.text
    store.close()


def test_start_list_and_get_run_with_critic_reviews() -> None:
    store = SQLiteStateStore(":memory:")
    plan_json = json.dumps(
        {
            "tasks": [
                {"id": "t1", "title": "Research", "description": "Find info", "depends_on": []},
                {"id": "t2", "title": "Summarize", "description": "Write summary", "depends_on": ["t1"]},
            ]
        }
    )
    pass_json = json.dumps({"passed": True, "score": 9, "feedback": "Good work."})
    mock_llm = MockProvider([plan_json, pass_json, pass_json], name="mock")

    def orch_factory(s: SQLiteStateStore, cfg: OrchestratorConfig) -> Orchestrator:
        return Orchestrator(
            llm_client=FallbackLLMClient([mock_llm]),
            state_store=s,
            config=cfg,
            worker_factory=lambda t: _FakeWorker(
                lambda p: AgentResult(
                    output=f"<script>alert('xss')</script> output-{t.id}",
                    status="completed",
                    total_tokens=25,
                )
            ),
        )

    app = create_app(state_store=store, orchestrator_factory=orch_factory)
    client = TestClient(app)

    resp = client.post("/runs", json={"goal": "Test goal", "enable_critic": True})
    assert resp.status_code == 202
    run_id = resp.json()["id"]

    detail = _wait_for_status(client, run_id, {"completed", "failed"})
    assert detail["status"] == "completed"
    assert detail["total_tokens"] == 50
    assert detail["enable_critic"] is True
    assert len(detail["tasks"]) == 2
    assert detail["tasks"][1]["depends_on"] == ["t1"]
    assert detail["tasks"][0]["critiques"][0]["verdict"] == "pass"
    assert detail["tasks"][0]["critiques"][0]["score"] == 9
    assert "<script>alert('xss')</script>" in detail["tasks"][0]["output"]

    runs_list = client.get("/runs").json()
    assert len(runs_list) == 1
    assert runs_list[0]["id"] == run_id
    assert runs_list[0]["task_count"] == 2
    assert runs_list[0]["total_tokens"] == 50

    traces = client.get(f"/runs/{run_id}/traces").json()
    assert isinstance(traces, list)
    assert len(traces) == len(detail["traces"])
    assert any(ev["event_type"] == "critic_review" for ev in traces)
    assert client.get("/runs/does-not-exist/traces").status_code == 404
    store.close()


def test_resume_run_endpoint_skips_completed_tasks() -> None:
    store = SQLiteStateStore(":memory:")
    store.create_run("run-resume-1", "Resume goal", config=OrchestratorConfig(enable_critic=False), status="failed")
    store.save_tasks(
        "run-resume-1",
        [
            TaskSpec(id="t1", title="Done", description="already done"),
            TaskSpec(id="t2", title="Retry", description="needs retry", depends_on=["t1"]),
        ],
    )
    store.update_task("run-resume-1", "t1", status="completed", attempt=1, output="cached-t1")
    store.update_task("run-resume-1", "t2", status="failed", attempt=3, error="boom")

    ran: list[str] = []

    def orch_factory(s: SQLiteStateStore, cfg: OrchestratorConfig) -> Orchestrator:
        return Orchestrator(
            llm_client=FallbackLLMClient([MockProvider([], name="unused")]),
            state_store=s,
            config=cfg,
            worker_factory=lambda t: _FakeWorker(
                lambda p: (ran.append(t.id) or AgentResult(output=f"fresh-{t.id}", status="completed"))
            ),
        )

    app = create_app(state_store=store, orchestrator_factory=orch_factory)
    client = TestClient(app)

    resp = client.post("/runs/run-resume-1/resume")
    assert resp.status_code == 202

    detail = _wait_for_status(client, "run-resume-1", {"completed", "failed"})
    assert detail["status"] == "completed"
    assert ran == ["t2"]
    assert detail["tasks"][0]["output"] == "cached-t1"
    assert detail["tasks"][1]["output"] == "fresh-t2"
    store.close()


def test_unknown_run_returns_404() -> None:
    store = SQLiteStateStore(":memory:")
    app = create_app(state_store=store)
    client = TestClient(app)

    assert client.get("/runs/does-not-exist").status_code == 404
    assert client.post("/runs/does-not-exist/resume").status_code == 404
    store.close()


def test_api_approval_approve_reject_and_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "api_approvals.db"
    workspace = tmp_path / "workspace"
    plan_json = json.dumps(
        {"tasks": [{"id": "t1", "title": "Write", "description": "Save api.txt"}]}
    )

    store_1 = SQLiteStateStore(db_path)
    llm_1 = MockProvider(
        [
            plan_json,
            make_tool_call_response(
                [
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "api.txt", "content": "approved via api"},
                    )
                ]
            ),
        ],
        name="mock",
    )

    def factory_1(s: SQLiteStateStore, cfg: OrchestratorConfig) -> Orchestrator:
        return Orchestrator(
            llm_client=FallbackLLMClient([llm_1]),
            tool_registry=create_default_registry(workspace_dir=workspace),
            state_store=s,
            workspace_dir=workspace,
            config=cfg,
        )

    app_1 = create_app(state_store=store_1, orchestrator_factory=factory_1)
    client_1 = TestClient(app_1)
    created = client_1.post("/runs", json={"goal": "Save api.txt", "enable_critic": False}).json()
    run_id = created["id"]

    paused = _wait_for_status(client_1, run_id, {"awaiting_approval"})
    assert not (workspace / "api.txt").exists()
    assert len(paused["pending_approvals"]) == 1
    approval_id = paused["pending_approvals"][0]["id"]
    assert paused["pending_approvals"][0]["file_path"] == "api.txt"
    assert paused["pending_approvals"][0]["content"] == "approved via api"
    store_1.close()

    # Simulate server restart with fresh store & app pointing to the same SQLite DB.
    store_2 = SQLiteStateStore(db_path)
    llm_2 = MockProvider(["Finished after approval."], name="mock")

    def factory_2(s: SQLiteStateStore, cfg: OrchestratorConfig) -> Orchestrator:
        return Orchestrator(
            llm_client=FallbackLLMClient([llm_2]),
            tool_registry=create_default_registry(workspace_dir=workspace),
            state_store=s,
            workspace_dir=workspace,
            config=cfg,
        )

    app_2 = create_app(state_store=store_2, orchestrator_factory=factory_2)
    client_2 = TestClient(app_2)

    after_restart = client_2.get(f"/runs/{run_id}").json()
    assert after_restart["status"] == "awaiting_approval"
    assert len(after_restart["pending_approvals"]) == 1

    approve_resp = client_2.post(f"/runs/{run_id}/approvals/{approval_id}/approve")
    assert approve_resp.status_code == 202

    finished = _wait_for_status(client_2, run_id, {"completed", "failed"})
    assert finished["status"] == "completed"
    assert finished["pending_approvals"] == []
    assert (workspace / "api.txt").read_text(encoding="utf-8") == "approved via api"

    # Now test reject endpoint on a second run.
    llm_3 = MockProvider(
        [
            plan_json,
            make_tool_call_response(
                [
                    ToolCall(
                        id="w2",
                        name="write_file",
                        arguments={"path": "reject.txt", "content": "should not exist"},
                    )
                ]
            ),
        ],
        name="mock",
    )

    def factory_3(s: SQLiteStateStore, cfg: OrchestratorConfig) -> Orchestrator:
        return Orchestrator(
            llm_client=FallbackLLMClient([llm_3]),
            tool_registry=create_default_registry(workspace_dir=workspace),
            state_store=s,
            workspace_dir=workspace,
            config=cfg,
        )

    app_3 = create_app(state_store=store_2, orchestrator_factory=factory_3)
    client_3 = TestClient(app_3)
    run_2 = client_3.post("/runs", json={"goal": "Save reject.txt", "enable_critic": False}).json()
    paused_2 = _wait_for_status(client_3, run_2["id"], {"awaiting_approval"})
    appr_2 = paused_2["pending_approvals"][0]["id"]

    rej_resp = client_3.post(f"/runs/{run_2['id']}/approvals/{appr_2}/reject")
    assert rej_resp.status_code == 200
    assert rej_resp.json()["status"] == "failed"
    assert not (workspace / "reject.txt").exists()
    detail_2 = client_3.get(f"/runs/{run_2['id']}").json()
    assert detail_2["tasks"][0]["attempt"] == 1
    store_2.close()
