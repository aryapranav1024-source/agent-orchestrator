"""Shared Pydantic models for execution plans, runs, tasks, and config."""

from __future__ import annotations

from collections import deque
import os
import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

RunStatus = Literal[
    "pending", "planning", "running", "awaiting_approval", "completed", "failed", "cancelled"
]
TaskStatus = Literal[
    "pending", "ready", "running", "awaiting_approval", "critiquing", "completed", "failed", "skipped"
]
CritiqueVerdict = Literal["pass", "fail", "not_reviewed"]
ApprovalStatus = Literal["pending", "approved", "rejected", "executed"]
TraceEventType = Literal[
    "model_call", "tool_call", "retry", "fallback", "critic_review", "approval"
]

_SECRET_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]+", re.IGNORECASE),
    re.compile(r"(x-goog-api-key[:=]\s*)[A-Za-z0-9._\-+/=]+", re.IGNORECASE),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{12,}\b"),
    re.compile(r"\bgsk_[0-9A-Za-z\-_]{12,}\b"),
]


def redact_secrets(text: str) -> str:
    """Mask API keys and auth tokens so they are never persisted in trace logs."""
    if not text:
        return text
    cleaned = text
    for env_name in ("GEMINI_API_KEY", "GROQ_API_KEY"):
        secret = os.getenv(env_name, "").strip()
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _SECRET_PATTERNS[0].sub(r"\1[REDACTED]", cleaned)
    cleaned = _SECRET_PATTERNS[1].sub(r"\1[REDACTED]", cleaned)
    for pattern in _SECRET_PATTERNS[2:]:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


class TraceEventRecord(BaseModel):
    """Persisted timeline event for model calls, tools, retries, fallbacks, reviews, and approvals."""

    id: int
    run_id: str
    task_id: str | None = None
    event_type: TraceEventType
    name: str
    status: str
    started_at: str
    duration_ms: float = 0.0
    tokens: int = 0
    summary: str = ""
    created_at: str


class TaskSpec(BaseModel):
    """A single planned task node in an ExecutionPlan DAG."""

    id: str = Field(..., min_length=1, description="Unique task identifier within the plan.")
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    role: str = Field(default="worker", min_length=1)
    depends_on: list[str] = Field(default_factory=list)
    acceptance_criteria: str = Field(default="")


class ExecutionPlan(BaseModel):
    """Validated directed acyclic graph (DAG) of tasks produced by the Planner."""

    tasks: list[TaskSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_dag(self) -> ExecutionPlan:
        if not self.tasks:
            raise ValueError("ExecutionPlan must contain at least one task.")

        seen_ids: set[str] = set()
        for task in self.tasks:
            if task.id in seen_ids:
                raise ValueError(f"Duplicate task ID found: '{task.id}'.")
            seen_ids.add(task.id)

        indegree: dict[str, int] = {task.id: 0 for task in self.tasks}
        dependents: dict[str, list[str]] = {task.id: [] for task in self.tasks}

        for task in self.tasks:
            seen_deps: set[str] = set()
            for dep in task.depends_on:
                if dep == task.id:
                    raise ValueError(f"Task '{task.id}' cannot depend on itself (cycle).")
                if dep not in seen_ids:
                    raise ValueError(
                        f"Task '{task.id}' depends on unknown task ID '{dep}'."
                    )
                if dep in seen_deps:
                    continue
                seen_deps.add(dep)
                indegree[task.id] += 1
                dependents[dep].append(task.id)

        queue: deque[str] = deque(tid for tid, deg in indegree.items() if deg == 0)
        visited = 0
        while queue:
            current = queue.popleft()
            visited += 1
            for nxt in dependents[current]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)

        if visited != len(self.tasks):
            raise ValueError("ExecutionPlan contains a dependency cycle.")

        return self

    def topological_order(self) -> list[TaskSpec]:
        """Return tasks ordered so every dependency appears before its dependents."""
        task_map = {task.id: task for task in self.tasks}
        indegree: dict[str, int] = {task.id: 0 for task in self.tasks}
        dependents: dict[str, list[str]] = {task.id: [] for task in self.tasks}

        for task in self.tasks:
            for dep in dict.fromkeys(task.depends_on):
                indegree[task.id] += 1
                dependents[dep].append(task.id)

        queue: deque[str] = deque(task.id for task in self.tasks if indegree[task.id] == 0)
        ordered: list[TaskSpec] = []
        while queue:
            current = queue.popleft()
            ordered.append(task_map[current])
            for nxt in dependents[current]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        return ordered


class OrchestratorConfig(BaseModel):
    """Runtime guardrails for the Orchestrator engine."""

    max_concurrency: int = Field(default=1, ge=1)
    task_timeout_seconds: float = Field(default=60.0, gt=0)
    max_task_retries: int = Field(default=2, ge=0, le=2)
    max_agent_steps: int = Field(default=8, ge=1)
    enable_critic: bool = True
    max_critic_retries: int = Field(default=2, ge=0, le=2)
    require_write_approval: bool = True


class ApprovalRecord(BaseModel):
    """Persisted human approval request for a file write."""

    id: int
    run_id: str
    task_id: str
    tool_name: str = "write_file"
    file_path: str
    content: str
    status: ApprovalStatus = "pending"
    created_at: str
    decided_at: str | None = None


class CritiqueResult(BaseModel):
    """Validated JSON review returned by the Critic agent."""

    passed: bool
    score: int = Field(..., ge=0, le=10)
    feedback: str = Field(..., min_length=1)
    verdict: CritiqueVerdict | None = None

    @model_validator(mode="after")
    def sync_verdict_and_score(self) -> CritiqueResult:
        if self.verdict is None:
            self.verdict = "pass" if self.passed else "fail"
        if self.verdict != "not_reviewed" and self.score < 1:
            raise ValueError("score must be between 1 and 10 for pass/fail reviews.")
        return self


class CritiqueRecord(BaseModel):
    """Persisted critic review row stored in SQLite."""

    id: int
    run_id: str
    task_id: str
    attempt: int
    verdict: CritiqueVerdict
    score: int
    feedback: str
    created_at: str


class TaskRecord(BaseModel):
    """Persisted state of a task within a run."""

    run_id: str
    id: str
    title: str
    description: str
    role: str
    acceptance_criteria: str = ""
    depends_on: list[str] = Field(default_factory=list)
    status: TaskStatus = "pending"
    attempt: int = 0
    max_retries: int = 2
    output: str | None = None
    error: str | None = None
    created_at: str
    updated_at: str


class RunRecord(BaseModel):
    """Persisted state of an orchestration run."""

    id: str
    goal: str
    status: RunStatus = "pending"
    final_output: str | None = None
    config: OrchestratorConfig = Field(default_factory=OrchestratorConfig)
    total_tokens: int = 0
    created_at: str
    updated_at: str
