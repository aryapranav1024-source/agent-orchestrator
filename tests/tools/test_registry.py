"""Tests for orchestrator.tools.registry."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from orchestrator.tools.registry import Tool, ToolRegistry


class EchoArgs(BaseModel):
    text: str


def test_registry_register_list_and_execute() -> None:
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="echo",
            description="Echo text back",
            args_model=EchoArgs,
            handler=lambda args: args.text.upper(),
        )
    )

    assert len(registry.list_tools()) == 1
    assert registry.get("echo") is not None
    defs = registry.to_definitions()
    assert defs[0].name == "echo"
    assert "text" in defs[0].parameters_schema["properties"]

    res = registry.execute("echo", {"text": "hello"})
    assert res.ok is True
    assert res.output == "HELLO"
    assert res.to_message_content() == "HELLO"


def test_registry_rejects_duplicate_tool() -> None:
    registry = ToolRegistry()
    tool = Tool(name="echo", description="d", args_model=EchoArgs, handler=lambda a: a.text)
    registry.register(tool)
    with pytest.raises(ValueError):
        registry.register(tool)


def test_registry_handles_unknown_invalid_and_failing_tools() -> None:
    registry = ToolRegistry()

    def boom(args: EchoArgs) -> str:
        raise RuntimeError("kaboom")

    registry.register(Tool(name="boom", description="fails", args_model=EchoArgs, handler=boom))

    unknown = registry.execute("missing", {})
    assert unknown.ok is False
    assert "Unknown tool" in (unknown.error or "")

    invalid = registry.execute("boom", {})
    assert invalid.ok is False
    assert "Invalid arguments" in (invalid.error or "")

    failed = registry.execute("boom", {"text": "x"})
    assert failed.ok is False
    assert "kaboom" in (failed.error or "")
    assert failed.to_message_content().startswith("ERROR:")
