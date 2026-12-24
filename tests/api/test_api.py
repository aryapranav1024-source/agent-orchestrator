"""Tests for orchestrator.api.app FastAPI endpoints and dashboard."""

from __future__ import annotations

import json
import time

from fastapi.testclient import TestClient

from orchestrator.agents.models import AgentResult
from orchestrator.api.app import create_app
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
