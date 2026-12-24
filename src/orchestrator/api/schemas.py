"""Pydantic request and response schemas for the FastAPI server."""

from __future__ import annotations

from pydantic import BaseModel, Field

from orchestrator.core.models import (
    ApprovalRecord,
    CritiqueRecord,
    RunStatus,
    TaskStatus,
    TraceEventRecord,
)


class CreateRunRequest(BaseModel):
    """Payload accepted by POST /runs."""

    goal: str = Field(..., min_length=1, max_length=4000)
    enable_critic: bool = True
    max_concurrency: int = Field(default=1, ge=1, le=4)
    task_timeout_seconds: float = Field(default=60.0, gt=0, le=600)


class RunSummaryResponse(BaseModel):
    """Compact run representation returned in lists and creation responses."""

    id: str
    goal: str
    status: RunStatus
    total_tokens: int
    task_count: int
    pending_approval_count: int = 0
    duration_seconds: float
    created_at: str
    updated_at: str


class TaskDetailResponse(BaseModel):
    """Task status, dependencies, timing, output, and critic reviews."""

    id: str
    title: str
    description: str
    role: str
    status: TaskStatus
    depends_on: list[str]
    attempt: int
    max_retries: int
    duration_seconds: float
    output: str | None = None
    error: str | None = None
    created_at: str
    updated_at: str
    critiques: list[CritiqueRecord] = Field(default_factory=list)


class RunDetailResponse(BaseModel):
    """Full run record with task DAG details and critic reviews."""

    id: str
    goal: str
    status: RunStatus
    final_output: str | None = None
    enable_critic: bool
    total_tokens: int
    duration_seconds: float
    created_at: str
    updated_at: str
    tasks: list[TaskDetailResponse] = Field(default_factory=list)
    pending_approvals: list[ApprovalRecord] = Field(default_factory=list)
    traces: list[TraceEventRecord] = Field(default_factory=list)
