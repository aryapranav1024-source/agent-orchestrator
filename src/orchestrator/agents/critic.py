"""Critic agent that reviews task outputs against task requirements."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import ValidationError

from orchestrator.core.models import CritiqueResult, TaskRecord
from orchestrator.llm.base import LLMClient
from orchestrator.llm.models import Message, ToolCall
from orchestrator.tools.filesystem import DEFAULT_WORKSPACE_DIR, resolve_workspace_path
from orchestrator.tools.registry import ToolResult

CRITIC_SYSTEM_PROMPT = """You are a strict quality-review critic agent.
Review the worker's output against the task instructions and acceptance criteria.
Respond ONLY with a valid JSON object matching this exact schema:
{
  "passed": true,
  "score": 8,
  "feedback": "Short, actionable explanation of why it passed or what must be fixed."
}
Rules:
- "passed" must be a boolean (true or false).
- "score" must be an integer from 1 to 10.
- "feedback" must be a non-empty string.
- Fail the task if the output is incomplete, incorrect, ignores acceptance criteria, or claims a file was saved without verifying it.
"""

_FILE_ACTION_RE = re.compile(r"\b(save|write|create|export|store|output)\b", re.IGNORECASE)
_FILE_PATH_RE = re.compile(
    r"(?:['\"`])?(?:(?:\./)?workspace/)?([A-Za-z0-9_./-]+\.(?:txt|md|json|csv|yaml|yml|py|html|xml|log))(?:['\"`])?",
    re.IGNORECASE,
)


def _normalize_workspace_relpath(raw_path: str) -> str:
    cleaned = raw_path.strip().strip("'\"`")
    if cleaned.startswith("./workspace/"):
        return cleaned[len("./workspace/") :]
    if cleaned.startswith("workspace/"):
        return cleaned[len("workspace/") :]
    return cleaned


def extract_expected_files(
    task: TaskRecord,
    tool_calls: list[ToolCall] | None = None,
) -> list[str]:
    """Return normalized workspace-relative file paths expected to be written by task."""
    expected: list[str] = []
    seen: set[str] = set()

    for call in tool_calls or []:
        if call.name == "write_file":
            raw_path = call.arguments.get("path")
            if isinstance(raw_path, str) and raw_path.strip():
                path_str = _normalize_workspace_relpath(raw_path)
                if path_str not in seen:
                    seen.add(path_str)
                    expected.append(path_str)

    if not expected:
        combined_text = f"{task.title}\n{task.description}\n{task.acceptance_criteria}"
        if _FILE_ACTION_RE.search(combined_text):
            for match in _FILE_PATH_RE.finditer(combined_text):
                candidate = _normalize_workspace_relpath(match.group(1))
                if candidate and candidate not in seen:
                    seen.add(candidate)
                    expected.append(candidate)

    return expected


def has_successful_write(
    tool_calls: list[ToolCall],
    tool_results: list[ToolResult],
    expected_path: str | None = None,
) -> bool:
    """Return True if a write_file call succeeded during this task (optionally for expected_path)."""
    for call, result in zip(tool_calls, tool_results):
        if call.name != "write_file" or not result.ok:
            continue
        if expected_path is None:
            return True
        raw_path = call.arguments.get("path")
        if isinstance(raw_path, str) and _normalize_workspace_relpath(raw_path) == expected_path:
            return True
    return False


def _format_tool_trace(
    tool_calls: list[ToolCall] | None,
    tool_results: list[ToolResult] | None,
) -> str:
    if not tool_calls:
        return "(no tool calls were made during this task)"
    lines: list[str] = []
    results = tool_results or []
    for idx, call in enumerate(tool_calls, start=1):
        args_str = json.dumps(call.arguments, ensure_ascii=False)
        if idx - 1 < len(results):
            res = results[idx - 1]
            status = "OK" if res.ok else "ERROR"
            detail = res.output if res.ok else (res.error or "unknown error")
            lines.append(f"{idx}. {call.name}({args_str}) -> [{status}] {detail}")
        else:
            lines.append(f"{idx}. {call.name}({args_str}) -> [RESULT UNAVAILABLE]")
    return "\n".join(lines)


class Critic:
    """Evaluates a worker's task output and verifies expected workspace files."""

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        workspace_dir: Path = DEFAULT_WORKSPACE_DIR,
        system_prompt: str = CRITIC_SYSTEM_PROMPT,
        max_validation_retries: int = 1,
    ) -> None:
        self.llm_client = llm_client
        self.workspace_dir = workspace_dir
        self.system_prompt = system_prompt
        self.max_validation_retries = max_validation_retries

    def _check_expected_files(
        self,
        task: TaskRecord,
        tool_calls: list[ToolCall] | None,
        tool_results: list[ToolResult] | None,
    ) -> tuple[str | None, str]:
        expected_files = extract_expected_files(task, tool_calls)
        if not expected_files:
            return None, "(no workspace file writes required)"

        missing: list[str] = []
        not_written: list[str] = []
        verified_lines: list[str] = []

        for rel_path in expected_files:
            try:
                resolved = resolve_workspace_path(rel_path, self.workspace_dir)
            except ValueError as exc:
                missing.append(f"{rel_path} ({exc})")
                continue
            if not resolved.exists() or not resolved.is_file():
                missing.append(rel_path)
                continue
            if tool_results is not None and not has_successful_write(
                tool_calls or [],
                tool_results,
                rel_path,
            ):
                not_written.append(rel_path)
                continue
            size = resolved.stat().st_size
            verified_lines.append(
                f"VERIFIED: workspace/{rel_path} exists on disk ({size} bytes)"
                + (
                    " and was written by a successful write_file call during this task."
                    if tool_results is not None
                    else "."
                )
            )

        errors: list[str] = []
        if missing:
            errors.append(
                "Required file(s) do not exist in workspace: "
                + ", ".join(missing)
                + ". Use write_file to save the file inside ./workspace."
            )
        if not_written:
            errors.append(
                "Required file(s) were NOT written by a successful write_file tool call during this task: "
                + ", ".join(not_written)
                + ". Call write_file to write the file inside ./workspace."
            )
        if errors:
            return " ".join(errors), "\n".join(errors)

        return None, "\n".join(verified_lines)

    def review(
        self,
        task: TaskRecord,
        output: str,
        *,
        tool_calls: list[ToolCall] | None = None,
        tool_results: list[ToolResult] | None = None,
    ) -> CritiqueResult:
        """Review a task's output and return a validated CritiqueResult."""
        file_error, file_verification = self._check_expected_files(task, tool_calls, tool_results)
        if file_error is not None:
            return CritiqueResult(
                passed=False,
                score=1,
                verdict="fail",
                feedback=file_error,
            )

        tool_trace = _format_tool_trace(tool_calls, tool_results)
        user_prompt = (
            f"Task ID: {task.id}\n"
            f"Title: {task.title}\n"
            f"Description: {task.description}\n"
            f"Acceptance criteria: {task.acceptance_criteria or '(none specified)'}\n\n"
            f"Tool calls & results executed during this task:\n{tool_trace}\n\n"
            f"File verification (checked by host code):\n{file_verification}\n\n"
            f"Worker output:\n{output}"
        )
        messages: list[Message] = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=user_prompt),
        ]

        last_error: Exception | None = None
        for attempt in range(self.max_validation_retries + 1):
            raw_content = ""
            try:
                data = self.llm_client.generate_json(messages, temperature=0.0)
                raw_content = json.dumps(data)
                return CritiqueResult.model_validate(data)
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
                            f"Your previous review was invalid: {exc}\n"
                            "Respond ONLY with valid JSON: "
                            '{"passed": true/false, "score": 1-10, "feedback": "..."}'
                        ),
                    )
                )

        return CritiqueResult(
            passed=True,
            score=0,
            verdict="not_reviewed",
            feedback=f"Output was not reviewed (invalid critic JSON): {last_error}",
        )
