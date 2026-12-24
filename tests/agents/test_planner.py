"""Tests for orchestrator.agents.planner."""

from __future__ import annotations

import json

import pytest

from orchestrator.agents.planner import Planner
from orchestrator.llm.client import FallbackLLMClient
from orchestrator.llm.mock import MockProvider


def test_planner_returns_validated_execution_plan() -> None:
    plan_json = json.dumps(
        {
            "tasks": [
                {"id": "t1", "title": "Research", "description": "Find facts", "depends_on": []},
                {"id": "t2", "title": "Write", "description": "Summarize", "depends_on": ["t1"]},
            ]
        }
    )
    mock = MockProvider([plan_json], name="mock")
    planner = Planner(FallbackLLMClient([mock]))

    plan = planner.plan("Research and summarize")
    assert [t.id for t in plan.tasks] == ["t1", "t2"]
    assert len(mock.calls) == 1


def test_planner_retries_once_on_invalid_dag() -> None:
    bad_cycle = json.dumps(
        {
            "tasks": [
                {"id": "t1", "title": "A", "description": "a", "depends_on": ["t2"]},
                {"id": "t2", "title": "B", "description": "b", "depends_on": ["t1"]},
            ]
        }
    )
    good_plan = json.dumps(
        {
            "tasks": [
                {"id": "t1", "title": "A", "description": "a", "depends_on": []},
                {"id": "t2", "title": "B", "description": "b", "depends_on": ["t1"]},
            ]
        }
    )
    mock = MockProvider([bad_cycle, good_plan], name="mock")
    planner = Planner(FallbackLLMClient([mock]))

    plan = planner.plan("Do A then B")
    assert [t.id for t in plan.tasks] == ["t1", "t2"]
    assert len(mock.calls) == 2
    assert "cycle" in mock.calls[1].messages[-1].content.lower()


def test_planner_raises_after_retry_exhausted() -> None:
    bad_dup = json.dumps(
        {
            "tasks": [
                {"id": "t1", "title": "A", "description": "a"},
                {"id": "t1", "title": "B", "description": "b"},
            ]
        }
    )
    mock = MockProvider([bad_dup, bad_dup], name="mock")
    planner = Planner(FallbackLLMClient([mock]))

    with pytest.raises(ValueError, match="Failed to produce a valid ExecutionPlan"):
        planner.plan("Broken plan")
