"""Run one real task with BaseAgent and print each step.

Usage:
    python scripts/demo_agent.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from orchestrator.agents import BaseAgent
from orchestrator.llm import create_default_client
from orchestrator.tools import create_default_registry


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    workspace_dir = ROOT / "workspace"
    llm_client = create_default_client(env_path=ROOT / ".env")
    registry = create_default_registry(workspace_dir=workspace_dir)

    agent = BaseAgent(
        name="demo-worker",
        system_prompt=(
            "You are a concise research and math assistant. "
            "Use the provided tools when helpful, and save any requested files inside ./workspace."
        ),
        llm_client=llm_client,
        tool_registry=registry,
        max_steps=8,
    )

    goal = (
        "Search the web for the height of the Eiffel Tower in meters, "
        "calculate its height in feet using the calculator tool (1 meter = 3.28084 feet), "
        "write a brief 2-line summary to 'eiffel_summary.txt' using write_file, "
        "and then respond with your final answer."
    )

    print(f"Goal: {goal}\n")
    result = agent.run(goal)

    for step in result.steps:
        print(f"=== Step {step.step} ===")
        if step.thought:
            print(f"Thought: {step.thought}")
        for call, tool_result in zip(step.tool_calls, step.tool_results):
            print(f"  Tool call  : {call.name}({call.arguments})")
            status = "OK" if tool_result.ok else "ERROR"
            text = tool_result.output if tool_result.ok else (tool_result.error or "")
            preview = text if len(text) <= 240 else text[:240] + "..."
            print(f"  Result [{status}]: {preview}")

    print("\n=== Final Result ===")
    print(f"Status       : {result.status}")
    print(f"Total tokens : {result.total_tokens}")
    if result.error:
        print(f"Error        : {result.error}")
    print(f"Output       : {result.output}")


if __name__ == "__main__":
    main()
