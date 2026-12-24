"""DAG orchestrator engine with bounded parallelism, retries, timeouts, and resume."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from concurrent.futures import TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from orchestrator.agents.base import BaseAgent
from orchestrator.agents.models import AgentResult
from orchestrator.core.models import (
    OrchestratorConfig,
    RunRecord,
    TaskRecord,
)
from orchestrator.llm.base import LLMClient
from orchestrator.state.store import SQLiteStateStore
from orchestrator.tools.filesystem import DEFAULT_WORKSPACE_DIR
from orchestrator.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from orchestrator.agents.critic import Critic
    from orchestrator.agents.planner import Planner

logger = logging.getLogger("orchestrator.core.engine")


class TaskRunner(Protocol):
    """Minimal interface for executing a single task prompt."""

    def run(self, goal: str) -> AgentResult:
        ...


WorkerFactory = Callable[[TaskRecord], TaskRunner]


def _build_task_prompt(task: TaskRecord, dep_outputs: dict[str, str]) -> str:
    sections = [
        f"Task ID: {task.id}",
        f"Title: {task.title}",
        f"Instructions: {task.description}",
    ]
    if task.acceptance_criteria:
        sections.append(f"Acceptance criteria: {task.acceptance_criteria}")
    if dep_outputs:
        dep_lines = [f"- {dep_id}:\n{output}" for dep_id, output in dep_outputs.items()]
        sections.append("Results from dependency tasks:\n" + "\n".join(dep_lines))
    return "\n\n".join(sections)


class Orchestrator:
    """Plans, schedules, executes, persists, and resumes multi-agent DAG runs."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        tool_registry: ToolRegistry | None = None,
        state_store: SQLiteStateStore | None = None,
        planner: Planner | None = None,
        critic: Critic | None = None,
        workspace_dir: Path = DEFAULT_WORKSPACE_DIR,
        config: OrchestratorConfig | None = None,
        worker_factory: WorkerFactory | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.state_store = state_store or SQLiteStateStore()
        self.workspace_dir = workspace_dir
        if planner is None:
            from orchestrator.agents.planner import Planner

            self.planner = Planner(llm_client)
        else:
            self.planner = planner
        self.config = config or OrchestratorConfig()
        if critic is None and self.config.enable_critic:
            from orchestrator.agents.critic import Critic

            self.critic: Critic | None = Critic(llm_client, workspace_dir=workspace_dir)
        else:
            self.critic = critic
        self._worker_factory = worker_factory or self._default_worker_factory

    def _default_worker_factory(self, task: TaskRecord) -> TaskRunner:
        return BaseAgent(
            name=f"{task.role}:{task.id}",
            system_prompt=(
                f"You are a focused '{task.role}' agent executing one task in a larger workflow. "
                "Use available tools when needed and return a concise, complete result."
            ),
            llm_client=self.llm_client,
            tool_registry=self.tool_registry,
            max_steps=self.config.max_agent_steps,
        )

    def run(
        self,
        goal: str,
        *,
        run_id: str | None = None,
        on_run_created: Callable[[str], None] | None = None,
        existing_run: bool = False,
    ) -> RunRecord:
        """Create (or execute an existing pending) run, plan its task DAG, execute it, and persist every transition."""
        rid = run_id or uuid.uuid4().hex[:12]
        if not existing_run:
            self.state_store.create_run(rid, goal, config=self.config, status="pending")
        if on_run_created is not None:
            on_run_created(rid)

        self.state_store.log_message(
            rid,
            task_id=None,
            agent_role="user",
            direction="user",
            content=goal,
        )

        self.state_store.update_run(rid, status="planning")
        try:
            plan = self.planner.plan(goal)
        except Exception as exc:
            logger.error("run_planning_failed run_id=%s error=%s", rid, exc)
            return self.state_store.update_run(
                rid,
                status="failed",
                final_output=f"Planning failed: {exc}",
            )

        self.state_store.save_tasks(
            rid,
            plan.topological_order(),
            max_retries=self.config.max_task_retries,
        )
        self.state_store.update_run(rid, status="running")
        return self._execute_dag(rid)

    def resume(self, run_id: str) -> RunRecord:
        """Resume an interrupted run without repeating already-completed tasks."""
        run_record = self.state_store.get_run(run_id)
        if run_record is None:
            raise KeyError(f"Run '{run_id}' not found.")
        if run_record.status == "completed":
            return run_record

        tasks = self.state_store.get_tasks(run_id)
        if not tasks:
            self.state_store.update_run(run_id, status="planning")
            try:
                plan = self.planner.plan(run_record.goal)
            except Exception as exc:
                return self.state_store.update_run(
                    run_id,
                    status="failed",
                    final_output=f"Planning failed on resume: {exc}",
                )
            self.state_store.save_tasks(
                run_id,
                plan.topological_order(),
                max_retries=self.config.max_task_retries,
            )
        else:
            reset_count = self.state_store.reset_interrupted_tasks(run_id)
            logger.info("run_resumed run_id=%s reset_tasks=%d", run_id, reset_count)

        self.state_store.update_run(run_id, status="running")
        return self._execute_dag(run_id)

    def _run_task_with_retries(self, task: TaskRecord, dep_outputs: dict[str, str]) -> TaskRecord:
        base_prompt = _build_task_prompt(task, dep_outputs)
        current_prompt = base_prompt
        self.state_store.log_message(
            task.run_id,
            task_id=task.id,
            agent_role=task.role,
            direction="user",
            content=base_prompt,
        )

        max_worker_attempts = task.max_retries + 1
        max_critic_attempts = self.config.max_critic_retries + 1
        worker_failures = 0
        critic_failures = 0
        attempt_num = task.attempt
        last_error = ""

        while True:
            attempt_num += 1
            self.state_store.update_task(
                task.run_id,
                task.id,
                status="running",
                attempt=attempt_num,
            )

            worker = self._worker_factory(task)
            with ThreadPoolExecutor(max_workers=1) as single_exec:
                future = single_exec.submit(worker.run, current_prompt)
                try:
                    result = future.result(timeout=self.config.task_timeout_seconds)
                except FutureTimeoutError:
                    worker_failures += 1
                    last_error = (
                        f"Task '{task.id}' timed out after {self.config.task_timeout_seconds}s."
                    )
                    logger.warning(
                        "task_timeout run_id=%s task_id=%s attempt=%d failure=%d/%d",
                        task.run_id,
                        task.id,
                        attempt_num,
                        worker_failures,
                        max_worker_attempts,
                    )
                    if worker_failures >= max_worker_attempts:
                        break
                    continue
                except Exception as exc:
                    worker_failures += 1
                    last_error = f"Task '{task.id}' raised exception: {exc}"
                    logger.warning(
                        "task_exception run_id=%s task_id=%s attempt=%d failure=%d/%d error=%s",
                        task.run_id,
                        task.id,
                        attempt_num,
                        worker_failures,
                        max_worker_attempts,
                        exc,
                    )
                    if worker_failures >= max_worker_attempts:
                        break
                    continue

            self.state_store.add_tokens(task.run_id, result.total_tokens)
            all_tool_calls = []
            all_tool_results = []
            for step in result.steps:
                for call, tool_result in zip(step.tool_calls, step.tool_results):
                    all_tool_calls.append(call)
                    all_tool_results.append(tool_result)
                    self.state_store.log_tool_call(
                        task.run_id,
                        task_id=task.id,
                        tool_name=call.name,
                        args=call.arguments,
                        result=tool_result.output if tool_result.ok else (tool_result.error or ""),
                        status="ok" if tool_result.ok else "error",
                    )

            if result.status == "completed":
                self.state_store.log_message(
                    task.run_id,
                    task_id=task.id,
                    agent_role=task.role,
                    direction="assistant",
                    content=result.output,
                    tokens=result.total_tokens,
                )

                from orchestrator.agents.critic import (
                    extract_expected_files,
                    has_successful_write,
                )

                expected_files = extract_expected_files(task)
                missing_writes = [
                    path
                    for path in expected_files
                    if not has_successful_write(all_tool_calls, all_tool_results, path)
                ]
                if missing_writes and worker_failures + 1 < max_worker_attempts:
                    worker_failures += 1
                    last_error = (
                        "File task finished without a successful write_file tool call for: "
                        + ", ".join(missing_writes)
                    )
                    logger.warning(
                        "task_missing_file_write run_id=%s task_id=%s attempt=%d missing=%s",
                        task.run_id,
                        task.id,
                        attempt_num,
                        missing_writes,
                    )
                    current_prompt = (
                        f"{base_prompt}\n\n"
                        f"You finished without calling write_file successfully for: "
                        f"{', '.join(missing_writes)}. "
                        "You must call the write_file tool to save the file inside ./workspace "
                        "before giving your final answer."
                    )
                    continue

                if self.config.enable_critic and self.critic is not None:
                    self.state_store.update_task(task.run_id, task.id, status="critiquing")
                    critique = self.critic.review(
                        task,
                        result.output,
                        tool_calls=all_tool_calls,
                        tool_results=all_tool_results,
                    )
                    self.state_store.save_critique(
                        task.run_id,
                        task.id,
                        attempt_num,
                        critique,
                    )
                    logger.info(
                        "task_critique run_id=%s task_id=%s attempt=%d verdict=%s score=%d",
                        task.run_id,
                        task.id,
                        attempt_num,
                        critique.verdict,
                        critique.score,
                    )

                    if critique.verdict == "fail":
                        critic_failures += 1
                        last_error = (
                            f"Critic rejected output (score {critique.score}/10): {critique.feedback}"
                        )
                        if critic_failures >= max_critic_attempts:
                            break
                        current_prompt = (
                            f"{base_prompt}\n\n"
                            f"Previous attempt was rejected by the critic "
                            f"(score {critique.score}/10).\n"
                            f"Feedback: {critique.feedback}\n"
                            "Please address this feedback and redo the task completely."
                        )
                        continue

                return self.state_store.update_task(
                    task.run_id,
                    task.id,
                    status="completed",
                    attempt=attempt_num,
                    output=result.output,
                    error=None,
                )

            worker_failures += 1
            last_error = result.error or f"Task ended with status '{result.status}'."
            logger.warning(
                "task_retry run_id=%s task_id=%s attempt=%d failure=%d/%d error=%s",
                task.run_id,
                task.id,
                attempt_num,
                worker_failures,
                max_worker_attempts,
                last_error,
            )
            if worker_failures >= max_worker_attempts:
                break

        return self.state_store.update_task(
            task.run_id,
            task.id,
            status="failed",
            error=last_error or "Task failed after retries.",
        )

    def _propagate_skips(self, run_id: str, tasks_by_id: dict[str, TaskRecord]) -> None:
        changed = True
        while changed:
            changed = False
            for tid, task in tasks_by_id.items():
                if task.status != "pending":
                    continue
                blocked_deps = [
                    dep
                    for dep in task.depends_on
                    if tasks_by_id[dep].status in ("failed", "skipped")
                ]
                if blocked_deps:
                    reason = f"Skipped because dependency failed/skipped: {', '.join(blocked_deps)}"
                    updated = self.state_store.update_task(
                        run_id,
                        tid,
                        status="skipped",
                        error=reason,
                    )
                    tasks_by_id[tid] = updated
                    changed = True

    def _execute_dag(self, run_id: str) -> RunRecord:
        tasks_list = self.state_store.get_tasks(run_id)
        tasks_by_id: dict[str, TaskRecord] = {t.id: t for t in tasks_list}
        in_flight: dict[Future[TaskRecord], str] = {}

        with ThreadPoolExecutor(max_workers=self.config.max_concurrency) as executor:
            while True:
                self._propagate_skips(run_id, tasks_by_id)

                available_slots = self.config.max_concurrency - len(in_flight)
                if available_slots > 0:
                    ready_tasks = [
                        t
                        for t in tasks_by_id.values()
                        if t.status == "pending"
                        and all(tasks_by_id[dep].status == "completed" for dep in t.depends_on)
                    ]
                    for task in ready_tasks[:available_slots]:
                        updated = self.state_store.update_task(run_id, task.id, status="ready")
                        tasks_by_id[task.id] = updated
                        dep_outputs = {
                            dep: tasks_by_id[dep].output or ""
                            for dep in task.depends_on
                        }
                        future = executor.submit(self._run_task_with_retries, updated, dep_outputs)
                        in_flight[future] = task.id

                if not in_flight:
                    break

                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for future in done:
                    tid = in_flight.pop(future)
                    tasks_by_id[tid] = future.result()

        final_tasks = self.state_store.get_tasks(run_id)
        failed_tasks = [t for t in final_tasks if t.status == "failed"]
        if failed_tasks:
            summary_lines = [
                f"- {t.id} ({t.status}): {t.error or ''}"
                for t in final_tasks
                if t.status in ("failed", "skipped")
            ]
            return self.state_store.update_run(
                run_id,
                status="failed",
                final_output="Run failed.\n" + "\n".join(summary_lines),
            )

        output_sections = [
            f"### {t.title} ({t.id})\n{t.output or ''}"
            for t in final_tasks
            if t.status == "completed"
        ]
        return self.state_store.update_run(
            run_id,
            status="completed",
            final_output="\n\n".join(output_sections),
        )
