"""Public API for the orchestrator tools package."""

from __future__ import annotations

from pathlib import Path

from orchestrator.tools.calculator import CalculatorArgs, make_calculator_tool, safe_calculate
from orchestrator.tools.filesystem import (
    DEFAULT_WORKSPACE_DIR,
    ReadFileArgs,
    WriteFileArgs,
    make_read_file_tool,
    make_write_file_tool,
    resolve_workspace_path,
)
from orchestrator.tools.registry import Tool, ToolRegistry, ToolResult
from orchestrator.tools.web_search import SearchFn, WebSearchArgs, make_web_search_tool


def create_default_registry(
    workspace_dir: Path = DEFAULT_WORKSPACE_DIR,
    search_fn: SearchFn | None = None,
) -> ToolRegistry:
    """Create a ToolRegistry with web_search, calculator, read_file, and write_file."""
    registry = ToolRegistry()
    registry.register(make_web_search_tool(search_fn=search_fn))
    registry.register(make_calculator_tool())
    registry.register(make_read_file_tool(workspace_dir=workspace_dir))
    registry.register(make_write_file_tool(workspace_dir=workspace_dir))
    return registry


__all__ = [
    "CalculatorArgs",
    "DEFAULT_WORKSPACE_DIR",
    "ReadFileArgs",
    "SearchFn",
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "WebSearchArgs",
    "WriteFileArgs",
    "create_default_registry",
    "make_calculator_tool",
    "make_read_file_tool",
    "make_web_search_tool",
    "make_write_file_tool",
    "resolve_workspace_path",
    "safe_calculate",
]
