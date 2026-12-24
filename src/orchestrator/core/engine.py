"""DAG orchestrator engine with bounded parallelism, retries, timeouts, and resume."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from concurrent.futures import TimeoutError as FutureTimeoutError
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from orchestrator.agents.base import BaseAgent
from orchestrator.agents.models import AgentResult
from orchestrator.core.models import (
    OrchestratorConfig,
    RunRecord,
    TaskRecord,
)
from orchestrator.llm.base import LLMClient
from orchestrator.llm.client import bind_trace_callback
from orchestrator.state.store import SQLiteStateStore
from orchestrator.tools.filesystem import (
    DEFAULT_WORKSPACE_DIR,
    ApprovalRejectedError,
    ApprovalRequiredError,
    make_write_file_tool,
    resolve_workspace_path,
)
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
InteractiveApprovalFn = Callable[[str, str], bool]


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
        interactive_approval: InteractiveApprovalFn | None = None,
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
        self._interactive_approval = interactive_approval

    def _trace_callback(self, run_id: str, task_id: str | None) -> Callable[[dict[str, Any]], None]:
        def _record(event: dict[str, Any]) -> None:
            self.state_store.log_trace(
                run_id,
                task_id=task_id,
                event_type=event["event_type"],
                name=event.get("name", "llm"),
                status=event.get("status", "ok"),
                started_at=event.get("started_at"),
                duration_ms=float(event.get("duration_ms", 0.0)),
                tokens=int(event.get("tokens", 0)),
                summary=str(event.get("summary", "")),
            )

        return _record

    def _build_task_registry(self, task: TaskRecord) -> ToolRegistry | None:
        if self.tool_registry is None:
            return None

        def _approval_callback(rel_path: str, content: str) -> str | None:
            existing = self.state_store.get_approvals(task.run_id, task_id=task.id)
            for rec in existing:
                if rec.tool_name == "write_file" and rec.file_path == rel_path and rec.content == content:
                    if rec.status == "executed":
                        return f"Wrote {len(content)} characters to workspace/{rel_path}"
                    if rec.status == "rejected":
                        raise ApprovalRejectedError(rel_path)
                    if rec.status == "pending" and self._interactive_approval is None:
                        raise ApprovalRequiredError(rec.id, rel_path, content)

            approval = self.state_store.create_approval(
                task.run_id,
                task.id,
                rel_path,
                content,
                tool_name="write_file",
            )
            self.state_store.log_trace(
                task.run_id,
                task_id=task.id,
                event_type="approval",
                name="write_file",
                status="pending",
                summary=f"Approval #{approval.id} requested for workspace/{rel_path} ({len(content)} chars).",
            )
            if self._interactive_approval is not None:
                appr_started = datetime.now(timezone.utc).isoformat()
                appr_t0 = time.perf_counter()
                approved = self._interactive_approval(rel_path, content)
                appr_ms = (time.perf_counter() - appr_t0) * 1000.0
                if not approved:
                    self.state_store.decide_approval(approval.id, "rejected")
                    self.state_store.log_trace(
                        task.run_id,
                        task_id=task.id,
                        event_type="approval",
                        name="write_file",
                        status="rejected",
                        started_at=appr_started,
                        duration_ms=appr_ms,
                        summary=f"Approval #{approval.id} rejected for workspace/{rel_path}.",
                    )
                    raise ApprovalRejectedError(rel_path)
                self.state_store.decide_approval(approval.id, "approved")
                target = resolve_workspace_path(rel_path, self.workspace_dir)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                self.state_store.decide_approval(approval.id, "executed")
                self.state_store.log_trace(
                    task.run_id,
                    task_id=task.id,
                    event_type="approval",
                    name="write_file",
                    status="executed",
                    started_at=appr_started,
                    duration_ms=appr_ms,
                    summary=f"Approval #{approval.id} approved and wrote workspace/{rel_path} ({len(content)} chars).",
                )
                return f"Wrote {len(content)} characters to workspace/{rel_path}"

            raise ApprovalRequiredError(approval.id, rel_path, content)

        def _mcp_approval_callback(
            namespaced_name: str,
            target_label: str,
            payload: dict[str, Any],
        ) -> str | None:
            content = json.dumps(payload, indent=2, sort_keys=True)
            existing = self.state_store.get_approvals(task.run_id, task_id=task.id)
            for rec in existing:
                if (
                    rec.tool_name == namespaced_name
                    and rec.file_path == target_label
                    and rec.content == content
                ):
                    if rec.status == "executed":
                        calls = self.state_store.get_tool_calls(task.run_id, task_id=task.id)
                        for call_row in reversed(calls):
                            if call_row["tool_name"] == namespaced_name and call_row["status"] == "ok":
                                try:
                                    return str(json.loads(call_row["result_json"]).get("output", ""))
                                except ValueError:
                                    return ""
                        return f"Approved MCP tool '{namespaced_name}' already executed."
                    if rec.status == "rejected":
                        raise ApprovalRejectedError(target_label)
                    if rec.status == "pending" and self._interactive_approval is None:
                        raise ApprovalRequiredError(rec.id, target_label, content)

            approval = self.state_store.create_approval(
                task.run_id,
                task.id,
                target_label,
                content,
                tool_name=namespaced_name,
            )
            self.state_store.log_trace(
                task.run_id,
                task_id=task.id,
                event_type="approval",
                name=namespaced_name,
                status="pending",
                summary=f"Approval #{approval.id} requested for {target_label}.",
            )
            if self._interactive_approval is not None:
                appr_started = datetime.now(timezone.utc).isoformat()
                appr_t0 = time.perf_counter()
                approved = self._interactive_approval(f"{namespaced_name} ({target_label})", content)
                appr_ms = (time.perf_counter() - appr_t0) * 1000.0
                if not approved:
                    self.state_store.decide_approval(approval.id, "rejected")
                    self.state_store.log_trace(
                        task.run_id,
                        task_id=task.id,
                        event_type="approval",
                        name=namespaced_name,
                        status="rejected",
                        started_at=appr_started,
                        duration_ms=appr_ms,
                        summary=f"Approval #{approval.id} rejected for {target_label}.",
                    )
                    raise ApprovalRejectedError(target_label)
                self.state_store.decide_approval(approval.id, "approved")
                return None  # Proceed to execute the MCP tool handler now.

            raise ApprovalRequiredError(approval.id, target_label, content)

        from orchestrator.tools.mcp_client import MCPDynamicArgs, call_mcp_tool
        from orchestrator.tools.registry import Tool

        task_registry = ToolRegistry()
        for tool in self.tool_registry.list_tools():
            if tool.name == "write_file" and self.config.require_write_approval:
                task_registry.register(
                    make_write_file_tool(
                        workspace_dir=self.workspace_dir,
                        approval_callback=_approval_callback,
                    )
                )
            elif tool.is_mcp and tool.requires_approval and tool.metadata:
                meta = tool.metadata

                def _make_wrapped_mcp(
                    t_name: str,
                    t_meta: dict[str, Any],
                ) -> Callable[[MCPDynamicArgs], str]:
                    def _wrapped(args: MCPDynamicArgs) -> str:
                        payload = args.model_dump()
                        label = f"mcp:{t_meta['server_name']}/{t_meta['raw_tool_name']}"
                        cached = _mcp_approval_callback(t_name, label, payload)
                        if cached is not None:
                            return cached
                        from orchestrator.tools.mcp_client import MCPServerConfig

                        cfg = MCPServerConfig.model_validate(t_meta["server_config"])
                        output = call_mcp_tool(cfg, str(t_meta["raw_tool_name"]), payload)
                        # Mark the approved interactive MCP call as executed.
                        for rec in reversed(
                            self.state_store.get_approvals(task.run_id, task_id=task.id)
                        ):
                            if rec.tool_name == t_name and rec.status == "approved":
                                self.state_store.decide_approval(rec.id, "executed")
                                self.state_store.log_trace(
                                    task.run_id,
                                    task_id=task.id,
                                    event_type="approval",
                                    name=t_name,
                                    status="executed",
                                    summary=f"Approval #{rec.id} executed {label}.",
                                )
                                break
                        return output

                    return _wrapped

                task_registry.register(
                    Tool(
                        name=tool.name,
                        description=tool.description,
                        args_model=MCPDynamicArgs,
                        handler=_make_wrapped_mcp(tool.name, meta),
                        parameters_schema_override=tool.parameters_schema_override,
                        requires_approval=True,
                        is_mcp=True,
                        metadata=meta,
                    )
                )
            else:
                task_registry.register(tool)
        return task_registry

    def _default_worker_factory(self, task: TaskRecord) -> TaskRunner:
        return BaseAgent(
            name=f"{task.role}:{task.id}",
            system_prompt=(
                f"You are a focused '{task.role}' agent executing one task in a larger workflow. "
                "Use available tools when needed and return a concise, complete result."
            ),
            llm_client=self.llm_client,
            tool_registry=self._build_task_registry(task),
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
            with bind_trace_callback(self._trace_callback(rid, None)):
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

    def approve_write(self, run_id: str, approval_id: int) -> RunRecord:
        """Approve a pending file write, write exact stored content, and resume the run."""
        approval = self.state_store.get_approval(approval_id)
        if approval is None or approval.run_id != run_id:
            raise KeyError(f"Approval '{approval_id}' not found for run '{run_id}'.")
        if approval.status != "pending":
            raise ValueError(f"Approval '{approval_id}' is already '{approval.status}'.")

        self.state_store.decide_approval(approval_id, "approved")
        if approval.tool_name == "write_file":
            target = resolve_workspace_path(approval.file_path, self.workspace_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(approval.content, encoding="utf-8")
            self.state_store.decide_approval(approval_id, "executed")
            write_msg = f"Wrote {len(approval.content)} characters to workspace/{approval.file_path}"
            self.state_store.log_trace(
                run_id,
                task_id=approval.task_id,
                event_type="approval",
                name="write_file",
                status="executed",
                summary=(
                    f"Approval #{approval_id} approved and wrote workspace/{approval.file_path} "
                    f"({len(approval.content)} chars)."
                ),
            )
            self.state_store.log_tool_call(
                run_id,
                task_id=approval.task_id,
                tool_name="write_file",
                args={"path": approval.file_path, "content": approval.content},
                result=write_msg,
                status="ok",
            )
        else:
            tool = self.tool_registry.get(approval.tool_name) if self.tool_registry else None
            if tool is None or not tool.metadata:
                raise RuntimeError(f"MCP tool '{approval.tool_name}' is not registered.")
            from orchestrator.tools.mcp_client import MCPServerConfig, call_mcp_tool

            cfg = MCPServerConfig.model_validate(tool.metadata["server_config"])
            args_payload = json.loads(approval.content)
            t0 = time.perf_counter()
            try:
                mcp_output = call_mcp_tool(cfg, str(tool.metadata["raw_tool_name"]), args_payload)
                dur_ms = (time.perf_counter() - t0) * 1000.0
                self.state_store.decide_approval(approval_id, "executed")
                self.state_store.log_tool_call(
                    run_id,
                    task_id=approval.task_id,
                    tool_name=approval.tool_name,
                    args=args_payload,
                    result=mcp_output,
                    status="ok",
                    duration_ms=dur_ms,
                )
                self.state_store.log_trace(
                    run_id,
                    task_id=approval.task_id,
                    event_type="approval",
                    name=approval.tool_name,
                    status="executed",
                    duration_ms=dur_ms,
                    summary=f"Approval #{approval_id} executed {approval.file_path}: {mcp_output[:200]}",
                )
            except Exception as exc:
                dur_ms = (time.perf_counter() - t0) * 1000.0
                self.state_store.decide_approval(approval_id, "executed")
                self.state_store.log_tool_call(
                    run_id,
                    task_id=approval.task_id,
                    tool_name=approval.tool_name,
                    args=args_payload,
                    result=str(exc),
                    status="error",
                    duration_ms=dur_ms,
                )
                self.state_store.log_trace(
                    run_id,
                    task_id=approval.task_id,
                    event_type="approval",
                    name=approval.tool_name,
                    status="error",
                    duration_ms=dur_ms,
                    summary=f"Approval #{approval_id} MCP tool failed: {exc}",
                )
        self.state_store.update_task(
            run_id,
            approval.task_id,
            status="pending",
            error=None,
        )
        return self.resume(run_id)

    def reject_write(self, run_id: str, approval_id: int) -> RunRecord:
        """Reject a pending file write, fail the task without retrying, and skip dependents."""
        approval = self.state_store.get_approval(approval_id)
        if approval is None or approval.run_id != run_id:
            raise KeyError(f"Approval '{approval_id}' not found for run '{run_id}'.")
        if approval.status != "pending":
            raise ValueError(f"Approval '{approval_id}' is already '{approval.status}'.")

        self.state_store.decide_approval(approval_id, "rejected")
        self.state_store.log_trace(
            run_id,
            task_id=approval.task_id,
            event_type="approval",
            name="write_file",
            status="rejected",
            summary=f"Approval #{approval_id} rejected for workspace/{approval.file_path}.",
        )
        self.state_store.update_task(
            run_id,
            approval.task_id,
            status="failed",
            error=f"File write rejected by user: workspace/{approval.file_path}",
        )
        tasks_by_id = {t.id: t for t in self.state_store.get_tasks(run_id)}
        self._propagate_skips(run_id, tasks_by_id)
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
            cb = self._trace_callback(task.run_id, task.id)

            def _run_bound(prompt_text: str) -> AgentResult:
                with bind_trace_callback(cb):
                    return worker.run(prompt_text)

            with ThreadPoolExecutor(max_workers=1) as single_exec:
                future = single_exec.submit(_run_bound, current_prompt)
                try:
                    result = future.result(timeout=self.config.task_timeout_seconds)
                except FutureTimeoutError:
                    worker_failures += 1
                    last_error = (
                        f"Task '{task.id}' timed out after {self.config.task_timeout_seconds}s."
                    )
                    self.state_store.log_trace(
                        task.run_id,
                        task_id=task.id,
                        event_type="retry",
                        name=f"task:{task.id}",
                        status="timeout",
                        duration_ms=self.config.task_timeout_seconds * 1000.0,
                        summary=f"attempt={attempt_num} {last_error}",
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
                    self.state_store.log_trace(
                        task.run_id,
                        task_id=task.id,
                        event_type="retry",
                        name=f"task:{task.id}",
                        status="error",
                        summary=f"attempt={attempt_num} {last_error}",
                    )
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
                for idx, (call, tool_result) in enumerate(zip(step.tool_calls, step.tool_results)):
                    dur_ms = (
                        step.tool_durations_ms[idx]
                        if idx < len(step.tool_durations_ms)
                        else 0.0
                    )
                    all_tool_calls.append(call)
                    all_tool_results.append(tool_result)
                    t_status = "ok" if tool_result.ok else "error"
                    t_text = tool_result.output if tool_result.ok else (tool_result.error or "")
                    self.state_store.log_tool_call(
                        task.run_id,
                        task_id=task.id,
                        tool_name=call.name,
                        args=call.arguments,
                        result=t_text,
                        status=t_status,
                        duration_ms=dur_ms,
                    )
                    self.state_store.log_trace(
                        task.run_id,
                        task_id=task.id,
                        event_type="tool_call",
                        name=call.name,
                        status=t_status,
                        duration_ms=dur_ms,
                        summary=t_text[:300],
                    )

            if result.status == "awaiting_approval":
                return self.state_store.update_task(
                    task.run_id,
                    task.id,
                    status="awaiting_approval",
                    attempt=attempt_num,
                    error=result.error,
                )

            if result.status == "rejected":
                return self.state_store.update_task(
                    task.run_id,
                    task.id,
                    status="failed",
                    attempt=attempt_num,
                    error=result.error or "File write rejected by user.",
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
                from orchestrator.llm.models import ToolCall
                from orchestrator.tools.registry import ToolResult

                executed_approvals = self.state_store.get_approvals(
                    task.run_id,
                    task_id=task.id,
                    status="executed",
                )
                for appr in executed_approvals:
                    if appr.tool_name != "write_file":
                        continue
                    if not has_successful_write(all_tool_calls, all_tool_results, appr.file_path):
                        all_tool_calls.append(
                            ToolCall(
                                id=f"approval-{appr.id}",
                                name="write_file",
                                arguments={"path": appr.file_path, "content": appr.content},
                            )
                        )
                        all_tool_results.append(
                            ToolResult(
                                tool_name="write_file",
                                ok=True,
                                output=(
                                    f"Wrote {len(appr.content)} characters to "
                                    f"workspace/{appr.file_path} (approved)"
                                ),
                            )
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
                    critic_started = datetime.now(timezone.utc).isoformat()
                    critic_t0 = time.perf_counter()
                    with bind_trace_callback(self._trace_callback(task.run_id, task.id)):
                        critique = self.critic.review(
                            task,
                            result.output,
                            tool_calls=all_tool_calls,
                            tool_results=all_tool_results,
                        )
                    critic_ms = (time.perf_counter() - critic_t0) * 1000.0
                    self.state_store.save_critique(
                        task.run_id,
                        task.id,
                        attempt_num,
                        critique,
                    )
                    self.state_store.log_trace(
                        task.run_id,
                        task_id=task.id,
                        event_type="critic_review",
                        name="critic",
                        status=critique.verdict or ("pass" if critique.passed else "fail"),
                        started_at=critic_started,
                        duration_ms=critic_ms,
                        summary=f"attempt={attempt_num} score={critique.score}/10 — {critique.feedback}",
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
                        self.state_store.log_trace(
                            task.run_id,
                            task_id=task.id,
                            event_type="retry",
                            name=f"task:{task.id}",
                            status="critic_retry",
                            summary=f"attempt={attempt_num} critic rejected ({critique.score}/10): {critique.feedback}",
                        )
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
        awaiting_tasks = [t for t in final_tasks if t.status == "awaiting_approval"]
        if awaiting_tasks:
            return self.state_store.update_run(
                run_id,
                status="awaiting_approval",
            )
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
