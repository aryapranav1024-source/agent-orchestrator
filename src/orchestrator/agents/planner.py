"""Planner agent that decomposes a goal into a validated ExecutionPlan DAG."""

from __future__ import annotations

import json

from pydantic import ValidationError

from orchestrator.core.models import ExecutionPlan
from orchestrator.llm.base import LLMClient
from orchestrator.llm.models import Message

PLANNER_SYSTEM_PROMPT = """You are a task planning agent.
Break the user's goal into a minimal, clear directed acyclic graph (DAG) of tasks.
Respond ONLY with a valid JSON object matching this exact schema:
{
  "tasks": [
    {
      "id": "t1",
      "title": "Short title",
      "description": "Concrete instructions for the worker agent",
      "role": "worker",
      "depends_on": [],
      "acceptance_criteria": "How to verify completion"
    }
  ]
}
Rules:
- Every task must have a unique id.
- depends_on may only reference ids defined in the same plan.
- No dependency cycles or self-dependencies.
- Independent tasks should have empty or disjoint depends_on so they can run in parallel.
"""


class Planner:
    """Turns a high-level goal into a Pydantic-validated ExecutionPlan DAG."""

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        system_prompt: str = PLANNER_SYSTEM_PROMPT,
        max_validation_retries: int = 1,
    ) -> None:
        self.llm_client = llm_client
        self.system_prompt = system_prompt
        self.max_validation_retries = max_validation_retries

    def plan(self, goal: str) -> ExecutionPlan:
        """Generate and validate an ExecutionPlan for the given goal."""
        messages: list[Message] = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=f"Goal: {goal}"),
        ]

        last_error: Exception | None = None
        for attempt in range(self.max_validation_retries + 1):
            raw_content = ""
            try:
                data = self.llm_client.generate_json(messages, temperature=0.0)
                raw_content = json.dumps(data)
                return ExecutionPlan.model_validate(data)
            except (json.JSONDecodeError, ValueError, ValidationError) as exc:
                last_error = exc
                if attempt >= self.max_validation_retries:
                    break
                if raw_content:
                    messages.append(Message(role="assistant", content=raw_content))
                messages.append(
                    Message(
                        role="user",
                        content=(
                            f"Your previous plan was invalid: {exc}\n"
                            "Please return a corrected JSON object matching the schema "
                            "with unique IDs, valid dependencies, and no cycles."
                        ),
                    )
                )

        raise ValueError(f"Failed to produce a valid ExecutionPlan: {last_error}") from last_error
