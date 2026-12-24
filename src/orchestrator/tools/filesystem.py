"""Workspace-scoped file read and write tools."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from orchestrator.tools.registry import Tool

DEFAULT_WORKSPACE_DIR = Path("workspace")


class ReadFileArgs(BaseModel):
    """Input arguments for reading a file inside ./workspace."""

    path: str = Field(..., min_length=1, description="Relative path inside the workspace directory.")


class WriteFileArgs(BaseModel):
    """Input arguments for writing a file inside ./workspace."""

    path: str = Field(..., min_length=1, description="Relative path inside the workspace directory.")
    content: str = Field(..., description="UTF-8 text content to write.")


def resolve_workspace_path(raw_path: str, workspace_dir: Path) -> Path:
    """Resolve raw_path strictly within workspace_dir, raising ValueError on escape."""
    workspace_root = workspace_dir.resolve()
    candidate = Path(raw_path)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (workspace_root / candidate).resolve()

    if not resolved.is_relative_to(workspace_root):
        raise ValueError(
            f"Access denied: path '{raw_path}' resolves outside workspace '{workspace_root}'."
        )
    return resolved


def make_read_file_tool(workspace_dir: Path = DEFAULT_WORKSPACE_DIR) -> Tool:
    """Create a read_file Tool restricted to workspace_dir."""

    def _run(args: ReadFileArgs) -> str:
        target = resolve_workspace_path(args.path, workspace_dir)
        if not target.exists():
            raise FileNotFoundError(f"File not found: '{args.path}'")
        if not target.is_file():
            raise IsADirectoryError(f"Path is not a file: '{args.path}'")
        return target.read_text(encoding="utf-8")

    return Tool(
        name="read_file",
        description="Read a UTF-8 text file located inside ./workspace.",
        args_model=ReadFileArgs,
        handler=_run,
    )


def make_write_file_tool(workspace_dir: Path = DEFAULT_WORKSPACE_DIR) -> Tool:
    """Create a write_file Tool restricted to workspace_dir."""

    def _run(args: WriteFileArgs) -> str:
        target = resolve_workspace_path(args.path, workspace_dir)
        if target == workspace_dir.resolve():
            raise ValueError("Cannot overwrite the workspace root directory.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(args.content, encoding="utf-8")
        rel = target.relative_to(workspace_dir.resolve())
        return f"Wrote {len(args.content)} characters to workspace/{rel.as_posix()}"

    return Tool(
        name="write_file",
        description="Write UTF-8 text content to a file located inside ./workspace.",
        args_model=WriteFileArgs,
        handler=_run,
    )
