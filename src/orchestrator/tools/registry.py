"""Typed tool registry with Pydantic validation and safe execution."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from orchestrator.llm.models import ToolDefinition


class ToolResult(BaseModel):
    """Structured outcome returned by executing a registered tool."""

    tool_name: str
    ok: bool
    output: str = ""
    error: str | None = None

    def to_message_content(self) -> str:
        """Format result text for feeding back into an LLM tool message."""
        if self.ok:
            return self.output
        return f"ERROR: {self.error or 'Unknown tool error'}"


@dataclass(frozen=True)
class Tool:
    """Definition of a callable tool backed by a Pydantic argument schema."""

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any], str]
    parameters_schema_override: dict[str, Any] | None = None
    requires_approval: bool = False
    is_mcp: bool = False
    metadata: dict[str, Any] | None = None

    def to_definition(self) -> ToolDefinition:
        """Convert this tool into an LLM-facing ToolDefinition schema."""
        schema = (
            self.parameters_schema_override
            if self.parameters_schema_override is not None
            else self.args_model.model_json_schema()
        )
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters_schema=schema,
        )


class ToolRegistry:
    """Stores tools, exports their JSON schemas, and executes calls safely."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool by its unique name."""
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        """Look up a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        """Return all registered tools in insertion order."""
        return list(self._tools.values())

    def to_definitions(self) -> list[ToolDefinition]:
        """Export LLM tool schemas for all registered tools."""
        return [tool.to_definition() for tool in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        """Validate arguments and invoke a tool without raising on tool errors."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                tool_name=name,
                ok=False,
                error=f"Unknown tool '{name}'.",
            )

        raw_args = arguments if arguments is not None else {}
        try:
            validated = tool.args_model.model_validate(raw_args)
        except ValidationError as exc:
            return ToolResult(
                tool_name=name,
                ok=False,
                error=f"Invalid arguments for '{name}': {exc}",
            )

        try:
            output = tool.handler(validated)
        except Exception as exc:
            from orchestrator.tools.filesystem import ApprovalControlError

            if isinstance(exc, ApprovalControlError):
                raise
            return ToolResult(
                tool_name=name,
                ok=False,
                error=f"Tool '{name}' failed: {exc}",
            )

        return ToolResult(
            tool_name=name,
            ok=True,
            output=str(output),
        )
