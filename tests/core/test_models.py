"""Tests for orchestrator.core.models DAG validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from orchestrator.core.models import ExecutionPlan, OrchestratorConfig, TaskSpec


def test_valid_dag_and_topological_order() -> None:
    plan = ExecutionPlan(
        tasks=[
            TaskSpec(id="t3", title="Summarize", description="d", depends_on=["t1", "t2"]),
            TaskSpec(id="t1", title="Fetch A", description="d"),
            TaskSpec(id="t2", title="Fetch B", description="d", depends_on=["t1"]),
        ]
    )
    ordered_ids = [t.id for t in plan.topological_order()]
    assert ordered_ids.index("t1") < ordered_ids.index("t2")
    assert ordered_ids.index("t2") < ordered_ids.index("t3")


def test_rejects_empty_plan() -> None:
    with pytest.raises(ValidationError, match="at least one task"):
        ExecutionPlan(tasks=[])


def test_rejects_duplicate_ids() -> None:
    with pytest.raises(ValidationError, match="Duplicate task ID"):
        ExecutionPlan(
            tasks=[
                TaskSpec(id="t1", title="A", description="d"),
                TaskSpec(id="t1", title="B", description="d"),
            ]
        )


def test_rejects_unknown_dependency() -> None:
    with pytest.raises(ValidationError, match="unknown task ID"):
        ExecutionPlan(
            tasks=[
                TaskSpec(id="t1", title="A", description="d", depends_on=["missing"]),
            ]
        )


def test_rejects_self_cycle() -> None:
    with pytest.raises(ValidationError, match="cannot depend on itself"):
        ExecutionPlan(
            tasks=[
                TaskSpec(id="t1", title="A", description="d", depends_on=["t1"]),
            ]
        )


def test_rejects_multi_node_cycle() -> None:
    with pytest.raises(ValidationError, match="cycle"):
        ExecutionPlan(
            tasks=[
                TaskSpec(id="t1", title="A", description="d", depends_on=["t2"]),
                TaskSpec(id="t2", title="B", description="d", depends_on=["t3"]),
                TaskSpec(id="t3", title="C", description="d", depends_on=["t1"]),
            ]
        )


def test_orchestrator_config_defaults_and_bounds() -> None:
    cfg = OrchestratorConfig()
    assert cfg.max_concurrency == 1
    assert cfg.max_task_retries == 2
    with pytest.raises(ValidationError):
        OrchestratorConfig(max_task_retries=3)
