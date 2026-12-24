"""Tests for orchestrator.tools.filesystem."""

from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator.tools.filesystem import (
    make_read_file_tool,
    make_write_file_tool,
    resolve_workspace_path,
)
from orchestrator.tools.registry import ToolRegistry


def _make_fs_registry(workspace: Path) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(make_read_file_tool(workspace_dir=workspace))
    registry.register(make_write_file_tool(workspace_dir=workspace))
    return registry


def test_read_and_write_inside_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    registry = _make_fs_registry(workspace)

    write_res = registry.execute(
        "write_file",
        {"path": "notes/hello.txt", "content": "hello world"},
    )
    assert write_res.ok is True
    assert "workspace/notes/hello.txt" in write_res.output

    read_res = registry.execute("read_file", {"path": "notes/hello.txt"})
    assert read_res.ok is True
    assert read_res.output == "hello world"


def test_read_missing_file_returns_error(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    registry = _make_fs_registry(workspace)

    res = registry.execute("read_file", {"path": "does_not_exist.txt"})
    assert res.ok is False
    assert "not found" in (res.error or "").lower()


def test_blocks_path_traversal_and_absolute_escape(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP SECRET", encoding="utf-8")

    registry = _make_fs_registry(workspace)

    for bad_path in ("../secret.txt", "sub/../../secret.txt", str(outside)):
        r_res = registry.execute("read_file", {"path": bad_path})
        assert r_res.ok is False
        assert "Access denied" in (r_res.error or "")

        w_res = registry.execute("write_file", {"path": bad_path, "content": "pwned"})
        assert w_res.ok is False
        assert "Access denied" in (w_res.error or "")

    assert outside.read_text(encoding="utf-8") == "TOP SECRET"


def test_blocks_symlink_escape(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    link = workspace / "link.txt"

    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host.")

    with pytest.raises(ValueError, match="Access denied"):
        resolve_workspace_path("link.txt", workspace)
