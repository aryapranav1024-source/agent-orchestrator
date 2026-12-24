"""Minimal tool-calling BaseAgent with bounded step loop."""

from __future__ import annotations

import time

from orchestrator.agents.models import AgentResult, AgentStep
from orchestrator.llm.base import LLMClient
from orchestrator.llm.models import Message
from orchestrator.tools.registry import ToolRegistry, ToolResult

DEFAULT_MAX_STEPS = 8


class BaseAgent:
    """Runs an iterative LLM -> tool call -> observe loop up to max_steps."""

    def __init__(
        self,
        *,
        name: str = "assistant",
        system_prompt: str = "You are a helpful assistant that uses tools when needed.",
        llm_client: LLMClient,
        tool_registry: ToolRegistry | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        temperature: float = 0.2,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        self.name = name
        self.system_prompt = system_prompt
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.max_steps = max_steps
        self.temperature = temperature

    def run(self, goal: str) -> AgentResult:
        """Execute goal using registered tools until a final answer or max_steps."""
        messages: list[Message] = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=goal),
        ]
        tool_defs = self.tool_registry.to_definitions() if self.tool_registry else None
        steps: list[AgentStep] = []
        total_tokens = 0

        for step_num in range(1, self.max_steps + 1):
            try:
                response = self.llm_client.generate(
                    messages,
                    temperature=self.temperature,
                    tools=tool_defs or None,
                )
            except Exception as exc:
                return AgentResult(
                    output="",
                    status="error",
                    steps=steps,
                    total_tokens=total_tokens,
                    error=str(exc),
                )

            total_tokens += response.usage.total_tokens or (
                response.usage.prompt_tokens + response.usage.completion_tokens
            )

            if not response.tool_calls:
                steps.append(AgentStep(step=step_num, thought=response.content))
                return AgentResult(
                    output=response.content,
                    status="completed",
                    steps=steps,
                    total_tokens=total_tokens,
                )

            messages.append(
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )

            step_results: list[ToolResult] = []
            step_durations: list[float] = []
            for call in response.tool_calls:
                tool_start = time.perf_counter()
                if self.tool_registry is None:
                    result = ToolResult(
                        tool_name=call.name,
                        ok=False,
                        error=f"No tool registry configured to run '{call.name}'.",
                    )
                else:
                    from orchestrator.tools.filesystem import (
                        ApprovalRejectedError,
                        ApprovalRequiredError,
                    )

                    try:
                        result = self.tool_registry.execute(call.name, call.arguments)
                    except ApprovalRequiredError as exc:
                        steps.append(
                            AgentStep(
                                step=step_num,
                                thought=response.content,
                                tool_calls=[call],
                                tool_results=step_results,
                                tool_durations_ms=step_durations,
                            )
                        )
                        return AgentResult(
                            output="",
                            status="awaiting_approval",
                            steps=steps,
                            total_tokens=total_tokens,
                            error=str(exc),
                            pending_approval_id=exc.approval_id,
                        )
                    except ApprovalRejectedError as exc:
                        elapsed_ms = (time.perf_counter() - tool_start) * 1000.0
                        steps.append(
                            AgentStep(
                                step=step_num,
                                thought=response.content,
                                tool_calls=[call],
                                tool_results=[
                                    ToolResult(
                                        tool_name=call.name,
                                        ok=False,
                                        error=str(exc),
                                    )
                                ],
                                tool_durations_ms=[elapsed_ms],
                            )
                        )
                        return AgentResult(
                            output="",
                            status="rejected",
                            steps=steps,
                            total_tokens=total_tokens,
                            error=str(exc),
                        )
                step_durations.append((time.perf_counter() - tool_start) * 1000.0)
                step_results.append(result)
                messages.append(
                    Message(
                        role="tool",
                        name=call.name,
                        tool_call_id=call.id,
                        content=result.to_message_content(),
                    )
                )

            steps.append(
                AgentStep(
                    step=step_num,
                    thought=response.content,
                    tool_calls=list(response.tool_calls),
                    tool_results=step_results,
                    tool_durations_ms=step_durations,
                )
            )

        return AgentResult(
            output="",
            status="max_steps",
            steps=steps,
            total_tokens=total_tokens,
            error=f"Reached maximum step limit ({self.max_steps}) without a final answer.",
        )
