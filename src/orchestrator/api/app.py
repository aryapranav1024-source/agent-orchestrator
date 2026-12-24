"""FastAPI application and dashboard routes for Agent Orchestrator."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse

from orchestrator.api.schemas import (
    CreateRunRequest,
    RunDetailResponse,
    RunSummaryResponse,
    TaskDetailResponse,
)
from orchestrator.core.engine import Orchestrator
from orchestrator.core.models import OrchestratorConfig, RunRecord, TraceEventRecord
from orchestrator.llm.client import create_default_client
from orchestrator.state.store import SQLiteStateStore
from orchestrator.tools import create_default_registry, register_mcp_tools

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_DB_PATH = Path("data/orchestrator.db")
DEFAULT_WORKSPACE_DIR = Path("workspace")

OrchestratorFactory = Callable[[SQLiteStateStore, OrchestratorConfig], Orchestrator]


def _duration_seconds(created_at: str, updated_at: str, *, active: bool = False) -> float:
    try:
        start = datetime.fromisoformat(created_at)
        end = datetime.now(timezone.utc) if active else datetime.fromisoformat(updated_at)
        return max(0.0, round((end - start).total_seconds(), 2))
    except ValueError:
        return 0.0


def _default_orchestrator_factory(
    state_store: SQLiteStateStore,
    config: OrchestratorConfig,
) -> Orchestrator:
    llm_client = create_default_client()
    registry = create_default_registry(workspace_dir=DEFAULT_WORKSPACE_DIR)
    register_mcp_tools(registry)
    return Orchestrator(
        llm_client=llm_client,
        tool_registry=registry,
        state_store=state_store,
        workspace_dir=DEFAULT_WORKSPACE_DIR,
        config=config,
    )


def _to_summary(
    run: RunRecord,
    task_count: int,
    pending_approval_count: int = 0,
) -> RunSummaryResponse:
    active = run.status in ("pending", "planning", "running")
    return RunSummaryResponse(
        id=run.id,
        goal=run.goal,
        status=run.status,
        total_tokens=run.total_tokens,
        task_count=task_count,
        pending_approval_count=pending_approval_count,
        duration_seconds=_duration_seconds(run.created_at, run.updated_at, active=active),
        created_at=run.created_at,
        updated_at=run.updated_at,
    )


def create_app(
    *,
    state_store: SQLiteStateStore | None = None,
    orchestrator_factory: OrchestratorFactory | None = None,
) -> FastAPI:
    """Create and configure the FastAPI app reusing the existing Orchestrator."""
    store = state_store or SQLiteStateStore(DEFAULT_DB_PATH)
    factory = orchestrator_factory or _default_orchestrator_factory
    active_threads: dict[str, threading.Thread] = {}
    threads_lock = threading.Lock()

    app = FastAPI(title="Agent Orchestrator", version="0.1.0")
    app.state.store = store
    app.state.active_threads = active_threads

    def _spawn_background(run_id: str, target: Callable[[], None]) -> None:
        def _runner() -> None:
            try:
                target()
            finally:
                with threads_lock:
                    active_threads.pop(run_id, None)

        thread = threading.Thread(target=_runner, name=f"orch-run-{run_id}", daemon=True)
        with threads_lock:
            active_threads[run_id] = thread
        thread.start()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")

    @app.post("/runs", response_model=RunSummaryResponse, status_code=status.HTTP_202_ACCEPTED)
    def start_run(payload: CreateRunRequest) -> RunSummaryResponse:
        config = OrchestratorConfig(
            max_concurrency=payload.max_concurrency,
            task_timeout_seconds=payload.task_timeout_seconds,
            max_task_retries=2,
            enable_critic=payload.enable_critic,
        )
        run_id = uuid.uuid4().hex[:12]
        run_record = store.create_run(run_id, payload.goal.strip(), config=config, status="pending")

        def _execute() -> None:
            try:
                orch = factory(store, config)
                orch.run(run_record.goal, run_id=run_id, existing_run=True)
            except Exception as exc:
                store.update_run(run_id, status="failed", final_output=f"Run failed: {exc}")

        _spawn_background(run_id, _execute)
        return _to_summary(run_record, task_count=0)

    @app.get("/runs", response_model=list[RunSummaryResponse])
    def list_runs(limit: int = 50) -> list[RunSummaryResponse]:
        bounded = max(1, min(limit, 200))
        runs = store.list_runs(limit=bounded)
        return [
            _to_summary(
                run,
                task_count=len(store.get_tasks(run.id)),
                pending_approval_count=len(store.get_approvals(run.id, status="pending")),
            )
            for run in runs
        ]

    @app.get("/runs/{run_id}", response_model=RunDetailResponse)
    def get_run(run_id: str) -> RunDetailResponse:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

        tasks = store.get_tasks(run_id)
        critiques = store.get_critiques(run_id)
        critiques_by_task: dict[str, list] = {}
        for review in critiques:
            critiques_by_task.setdefault(review.task_id, []).append(review)

        task_details = [
            TaskDetailResponse(
                id=t.id,
                title=t.title,
                description=t.description,
                role=t.role,
                status=t.status,
                depends_on=t.depends_on,
                attempt=t.attempt,
                max_retries=t.max_retries,
                duration_seconds=_duration_seconds(
                    t.created_at,
                    t.updated_at,
                    active=t.status in ("ready", "running", "critiquing"),
                ),
                output=t.output,
                error=t.error,
                created_at=t.created_at,
                updated_at=t.updated_at,
                critiques=critiques_by_task.get(t.id, []),
            )
            for t in tasks
        ]

        return RunDetailResponse(
            id=run.id,
            goal=run.goal,
            status=run.status,
            final_output=run.final_output,
            enable_critic=run.config.enable_critic,
            total_tokens=run.total_tokens,
            duration_seconds=_duration_seconds(
                run.created_at,
                run.updated_at,
                active=run.status in ("pending", "planning", "running"),
            ),
            created_at=run.created_at,
            updated_at=run.updated_at,
            tasks=task_details,
            pending_approvals=store.get_approvals(run_id, status="pending"),
            traces=store.get_traces(run_id),
        )

    @app.get("/runs/{run_id}/traces", response_model=list[TraceEventRecord])
    def get_run_traces(run_id: str, task_id: str | None = None) -> list[TraceEventRecord]:
        if store.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return store.get_traces(run_id, task_id=task_id)

    @app.post(
        "/runs/{run_id}/approvals/{approval_id}/approve",
        response_model=RunSummaryResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def approve_write(run_id: str, approval_id: int) -> RunSummaryResponse:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        approval = store.get_approval(approval_id)
        if approval is None or approval.run_id != run_id:
            raise HTTPException(status_code=404, detail=f"Approval '{approval_id}' not found.")
        if approval.status != "pending":
            raise HTTPException(
                status_code=409,
                detail=f"Approval '{approval_id}' is already '{approval.status}'.",
            )

        def _execute() -> None:
            try:
                orch = factory(store, run.config)
                orch.approve_write(run_id, approval_id)
            except Exception as exc:
                store.update_run(run_id, status="failed", final_output=f"Approval failed: {exc}")

        _spawn_background(run_id, _execute)
        return _to_summary(
            run,
            task_count=len(store.get_tasks(run_id)),
            pending_approval_count=max(0, len(store.get_approvals(run_id, status="pending")) - 1),
        )

    @app.post(
        "/runs/{run_id}/approvals/{approval_id}/reject",
        response_model=RunSummaryResponse,
    )
    def reject_write(run_id: str, approval_id: int) -> RunSummaryResponse:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        approval = store.get_approval(approval_id)
        if approval is None or approval.run_id != run_id:
            raise HTTPException(status_code=404, detail=f"Approval '{approval_id}' not found.")
        if approval.status != "pending":
            raise HTTPException(
                status_code=409,
                detail=f"Approval '{approval_id}' is already '{approval.status}'.",
            )

        orch = factory(store, run.config)
        updated_run = orch.reject_write(run_id, approval_id)
        return _to_summary(
            updated_run,
            task_count=len(store.get_tasks(run_id)),
            pending_approval_count=len(store.get_approvals(run_id, status="pending")),
        )

    @app.post(
        "/runs/{run_id}/resume",
        response_model=RunSummaryResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def resume_run(run_id: str) -> RunSummaryResponse:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

        with threads_lock:
            existing = active_threads.get(run_id)
            if existing is not None and existing.is_alive():
                raise HTTPException(
                    status_code=409,
                    detail=f"Run '{run_id}' is already running.",
                )

        def _execute() -> None:
            try:
                orch = factory(store, run.config)
                orch.resume(run_id)
            except Exception as exc:
                store.update_run(run_id, status="failed", final_output=f"Resume failed: {exc}")

        _spawn_background(run_id, _execute)
        return _to_summary(run, task_count=len(store.get_tasks(run_id)))

    return app


app = create_app()
