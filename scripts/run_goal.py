"""Run a goal through the Orchestrator or resume an interrupted run.

Usage:
    python scripts/run_goal.py "Research and summarize ..."
    python scripts/run_goal.py --resume RUN_ID
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from orchestrator.core import Orchestrator, OrchestratorConfig
from orchestrator.llm import create_default_client
from orchestrator.state import SQLiteStateStore
from orchestrator.tools import create_default_registry, register_mcp_tools


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute or resume an orchestrated goal.")
    parser.add_argument("goal", nargs="?", help="Goal to plan and execute.")
    parser.add_argument("--resume", metavar="RUN_ID", help="Resume an interrupted run by ID.")
    parser.add_argument(
        "--db",
        default=str(ROOT / "data" / "orchestrator.db"),
        help="Path to SQLite state database.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-task timeout in seconds.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Maximum parallel tasks (default: 1).",
    )
    parser.add_argument(
        "--no-critic",
        action="store_true",
        help="Disable critic reviews to save API calls.",
    )
    args = parser.parse_args()

    if bool(args.goal) == bool(args.resume):
        parser.error("Provide either a positional goal OR --resume RUN_ID.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    store = SQLiteStateStore(args.db)
    llm_client = create_default_client(env_path=ROOT / ".env")
    workspace_dir = ROOT / "workspace"
    registry = create_default_registry(workspace_dir=workspace_dir)
    register_mcp_tools(registry, config_path=ROOT / "mcp_servers.json")
    config = OrchestratorConfig(
        max_concurrency=max(1, args.concurrency),
        task_timeout_seconds=args.timeout,
        max_task_retries=2,
        enable_critic=not args.no_critic,
    )
    def _prompt_approval(rel_path: str, content: str) -> bool:
        print("\n=== File Write Approval Required ===")
        print(f"Path: workspace/{rel_path}")
        print("--- Content ---")
        print(content)
        print("---------------")
        while True:
            answer = input("Approve this file write? [y/n]: ").strip().lower()
            if answer in ("y", "yes"):
                return True
            if answer in ("n", "no"):
                return False
            print("Please enter y or n.")

    orchestrator = Orchestrator(
        llm_client=llm_client,
        tool_registry=registry,
        state_store=store,
        workspace_dir=workspace_dir,
        config=config,
        interactive_approval=_prompt_approval,
    )

    if args.resume:
        print(f"Run ID: {args.resume} (resuming)", flush=True)
        run_record = orchestrator.resume(args.resume)
    else:
        run_record = orchestrator.run(
            args.goal,
            on_run_created=lambda rid: print(f"Run ID: {rid}", flush=True),
        )

    tasks = store.get_tasks(run_record.id)
    print("\n=== Tasks ===")
    for task in tasks:
        print(f"- [{task.status}] {task.id}: {task.title} (attempts={task.attempt})")
        if task.error:
            print(f"    error: {task.error}")
        critiques = store.get_critiques(run_record.id, task_id=task.id)
        for review in critiques:
            print(
                f"    critic [attempt {review.attempt}]: "
                f"{review.verdict} ({review.score}/10) - {review.feedback}"
            )

    print("\n=== Final Result ===")
    print(f"Run ID       : {run_record.id}")
    print(f"Status       : {run_record.status}")
    print(f"Total tokens : {run_record.total_tokens}")
    print(f"\n{run_record.final_output or ''}")
    store.close()


if __name__ == "__main__":
    main()
