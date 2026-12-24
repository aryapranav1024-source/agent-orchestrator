"""Thread-safe SQLite state store for runs, tasks, messages, and tool calls."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from orchestrator.core.models import (
    ApprovalRecord,
    ApprovalStatus,
    CritiqueRecord,
    CritiqueResult,
    OrchestratorConfig,
    RunRecord,
    RunStatus,
    TaskRecord,
    TaskSpec,
    TaskStatus,
    TraceEventRecord,
    TraceEventType,
    redact_secrets,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    status TEXT NOT NULL,
    final_output TEXT,
    config_json TEXT NOT NULL,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    run_id TEXT NOT NULL,
    id TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    role TEXT NOT NULL,
    acceptance_criteria TEXT NOT NULL DEFAULT '',
    depends_on_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0,
    max_retries INTEGER NOT NULL DEFAULT 2,
    output TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, id),
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    task_id TEXT,
    agent_role TEXT NOT NULL,
    direction TEXT NOT NULL,
    content TEXT NOT NULL,
    tokens INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    task_id TEXT,
    tool_name TEXT NOT NULL,
    args_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    status TEXT NOT NULL,
    duration_ms REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS critiques (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    score INTEGER NOT NULL,
    feedback TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    tool_name TEXT NOT NULL DEFAULT 'write_file',
    file_path TEXT NOT NULL,
    content TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    decided_at TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    task_id TEXT,
    event_type TEXT NOT NULL,
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    duration_ms REAL NOT NULL DEFAULT 0.0,
    tokens INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteStateStore:
    """Persists orchestration state to SQLite in WAL mode."""

    def __init__(self, db_path: str | Path = "data/orchestrator.db") -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_run(self, row: sqlite3.Row) -> RunRecord:
        return RunRecord(
            id=row["id"],
            goal=row["goal"],
            status=row["status"],
            final_output=row["final_output"],
            config=OrchestratorConfig.model_validate_json(row["config_json"]),
            total_tokens=row["total_tokens"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_task(self, row: sqlite3.Row) -> TaskRecord:
        return TaskRecord(
            run_id=row["run_id"],
            id=row["id"],
            title=row["title"],
            description=row["description"],
            role=row["role"],
            acceptance_criteria=row["acceptance_criteria"],
            depends_on=json.loads(row["depends_on_json"]),
            status=row["status"],
            attempt=row["attempt"],
            max_retries=row["max_retries"],
            output=row["output"],
            error=row["error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_run(
        self,
        run_id: str,
        goal: str,
        config: OrchestratorConfig | None = None,
        status: RunStatus = "pending",
    ) -> RunRecord:
        cfg = config or OrchestratorConfig()
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO runs (id, goal, status, final_output, config_json, total_tokens, created_at, updated_at)
                VALUES (?, ?, ?, NULL, ?, 0, ?, ?)
                """,
                (run_id, goal, status, cfg.model_dump_json(), now, now),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return self._row_to_run(row)

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return self._row_to_run(row) if row is not None else None

    def list_runs(self, limit: int = 50) -> list[RunRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_run(row) for row in rows]

    def update_run(
        self,
        run_id: str,
        *,
        status: RunStatus | None = None,
        final_output: str | None = None,
    ) -> RunRecord:
        updates: list[str] = ["updated_at = ?"]
        params: list[Any] = [_now_iso()]
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if final_output is not None:
            updates.append("final_output = ?")
            params.append(final_output)
        params.append(run_id)
        with self._lock:
            self._conn.execute(
                f"UPDATE runs SET {', '.join(updates)} WHERE id = ?",
                tuple(params),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Run '{run_id}' not found.")
        return self._row_to_run(row)

    def add_tokens(self, run_id: str, tokens: int) -> None:
        if tokens <= 0:
            return
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET total_tokens = total_tokens + ?, updated_at = ? WHERE id = ?",
                (tokens, _now_iso(), run_id),
            )
            self._conn.commit()

    def save_tasks(
        self,
        run_id: str,
        tasks: list[TaskSpec],
        *,
        max_retries: int = 2,
    ) -> list[TaskRecord]:
        now = _now_iso()
        with self._lock:
            for task in tasks:
                self._conn.execute(
                    """
                    INSERT INTO tasks (
                        run_id, id, title, description, role, acceptance_criteria,
                        depends_on_json, status, attempt, max_retries, output, error,
                        created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?, NULL, NULL, ?, ?)
                    """,
                    (
                        run_id,
                        task.id,
                        task.title,
                        task.description,
                        task.role,
                        task.acceptance_criteria,
                        json.dumps(task.depends_on),
                        max_retries,
                        now,
                        now,
                    ),
                )
            self._conn.commit()
        return self.get_tasks(run_id)

    def get_tasks(self, run_id: str) -> list[TaskRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM tasks WHERE run_id = ? ORDER BY rowid ASC",
                (run_id,),
            ).fetchall()
        return [self._row_to_task(row) for row in rows]

    def update_task(
        self,
        run_id: str,
        task_id: str,
        *,
        status: TaskStatus | None = None,
        attempt: int | None = None,
        output: str | None = None,
        error: str | None = None,
    ) -> TaskRecord:
        updates: list[str] = ["updated_at = ?"]
        params: list[Any] = [_now_iso()]
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if attempt is not None:
            updates.append("attempt = ?")
            params.append(attempt)
        if output is not None:
            updates.append("output = ?")
            params.append(output)
        if error is not None:
            updates.append("error = ?")
            params.append(error)
        params.extend([run_id, task_id])

        with self._lock:
            self._conn.execute(
                f"UPDATE tasks SET {', '.join(updates)} WHERE run_id = ? AND id = ?",
                tuple(params),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM tasks WHERE run_id = ? AND id = ?",
                (run_id, task_id),
            ).fetchone()
        if row is None:
            raise KeyError(f"Task '{task_id}' not found for run '{run_id}'.")
        return self._row_to_task(row)

    def reset_interrupted_tasks(self, run_id: str) -> int:
        """Reset ready, running, critiquing, failed, and skipped tasks to pending while keeping completed ones."""
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE tasks
                SET status = 'pending', attempt = 0, error = NULL, updated_at = ?
                WHERE run_id = ? AND status IN ('ready', 'running', 'critiquing', 'failed', 'skipped')
                """,
                (_now_iso(), run_id),
            )
            self._conn.commit()
            return cursor.rowcount

    def log_message(
        self,
        run_id: str,
        *,
        task_id: str | None,
        agent_role: str,
        direction: str,
        content: str,
        tokens: int = 0,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO messages (run_id, task_id, agent_role, direction, content, tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, task_id, agent_role, direction, content, tokens, _now_iso()),
            )
            self._conn.commit()

    def log_tool_call(
        self,
        run_id: str,
        *,
        task_id: str | None,
        tool_name: str,
        args: dict[str, Any],
        result: str,
        status: str,
        duration_ms: float = 0.0,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tool_calls (
                    run_id, task_id, tool_name, args_json, result_json, status, duration_ms, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    task_id,
                    tool_name,
                    json.dumps(args),
                    json.dumps({"output": result}),
                    status,
                    duration_ms,
                    _now_iso(),
                ),
            )
            self._conn.commit()

    def get_messages(self, run_id: str, task_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if task_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM messages WHERE run_id = ? ORDER BY id ASC",
                    (run_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM messages WHERE run_id = ? AND task_id = ? ORDER BY id ASC",
                    (run_id, task_id),
                ).fetchall()
        return [dict(row) for row in rows]

    def get_tool_calls(self, run_id: str, task_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if task_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM tool_calls WHERE run_id = ? ORDER BY id ASC",
                    (run_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM tool_calls WHERE run_id = ? AND task_id = ? ORDER BY id ASC",
                    (run_id, task_id),
                ).fetchall()
        return [dict(row) for row in rows]

    def save_critique(
        self,
        run_id: str,
        task_id: str,
        attempt: int,
        result: CritiqueResult,
    ) -> CritiqueRecord:
        verdict = result.verdict or ("pass" if result.passed else "fail")
        now = _now_iso()
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT INTO critiques (run_id, task_id, attempt, verdict, score, feedback, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, task_id, attempt, verdict, result.score, result.feedback, now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM critiques WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        return CritiqueRecord(**dict(row))

    def get_critiques(self, run_id: str, task_id: str | None = None) -> list[CritiqueRecord]:
        with self._lock:
            if task_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM critiques WHERE run_id = ? ORDER BY id ASC",
                    (run_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM critiques WHERE run_id = ? AND task_id = ? ORDER BY id ASC",
                    (run_id, task_id),
                ).fetchall()
        return [CritiqueRecord(**dict(row)) for row in rows]

    def create_approval(
        self,
        run_id: str,
        task_id: str,
        file_path: str,
        content: str,
        *,
        tool_name: str = "write_file",
    ) -> ApprovalRecord:
        now = _now_iso()
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT INTO approvals (run_id, task_id, tool_name, file_path, content, status, created_at, decided_at)
                VALUES (?, ?, ?, ?, ?, 'pending', ?, NULL)
                """,
                (run_id, task_id, tool_name, file_path, content, now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM approvals WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        return ApprovalRecord(**dict(row))

    def get_approval(self, approval_id: int) -> ApprovalRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM approvals WHERE id = ?",
                (approval_id,),
            ).fetchone()
        return ApprovalRecord(**dict(row)) if row is not None else None

    def get_approvals(
        self,
        run_id: str,
        *,
        task_id: str | None = None,
        status: ApprovalStatus | None = None,
    ) -> list[ApprovalRecord]:
        clauses = ["run_id = ?"]
        params: list[Any] = [run_id]
        if task_id is not None:
            clauses.append("task_id = ?")
            params.append(task_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where_sql = " AND ".join(clauses)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM approvals WHERE {where_sql} ORDER BY id ASC",
                tuple(params),
            ).fetchall()
        return [ApprovalRecord(**dict(row)) for row in rows]

    def decide_approval(self, approval_id: int, decision: ApprovalStatus) -> ApprovalRecord:
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                "UPDATE approvals SET status = ?, decided_at = ? WHERE id = ?",
                (decision, now, approval_id),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM approvals WHERE id = ?",
                (approval_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Approval '{approval_id}' not found.")
        return ApprovalRecord(**dict(row))

    def log_trace(
        self,
        run_id: str,
        *,
        task_id: str | None = None,
        event_type: TraceEventType,
        name: str,
        status: str,
        started_at: str | None = None,
        duration_ms: float = 0.0,
        tokens: int = 0,
        summary: str = "",
    ) -> TraceEventRecord:
        now = _now_iso()
        safe_name = redact_secrets(name)[:200]
        safe_summary = redact_secrets(summary)[:1000]
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT INTO traces (
                    run_id, task_id, event_type, name, status,
                    started_at, duration_ms, tokens, summary, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    task_id,
                    event_type,
                    safe_name,
                    status,
                    started_at or now,
                    round(max(0.0, duration_ms), 2),
                    max(0, int(tokens)),
                    safe_summary,
                    now,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM traces WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        return TraceEventRecord(**dict(row))

    def get_traces(self, run_id: str, task_id: str | None = None) -> list[TraceEventRecord]:
        with self._lock:
            if task_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM traces WHERE run_id = ? ORDER BY started_at ASC, id ASC",
                    (run_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM traces WHERE run_id = ? AND task_id = ? ORDER BY started_at ASC, id ASC",
                    (run_id, task_id),
                ).fetchall()
        return [TraceEventRecord(**dict(row)) for row in rows]
