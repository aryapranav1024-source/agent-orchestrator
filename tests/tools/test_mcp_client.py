"""Tests for MCP client discovery, tool execution, fault tolerance, and approvals."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from orchestrator.core.engine import Orchestrator
from orchestrator.core.models import OrchestratorConfig
from orchestrator.llm.client import FallbackLLMClient
from orchestrator.llm.mock import MockProvider, make_tool_call_response
from orchestrator.llm.models import ToolCall
from orchestrator.state.store import SQLiteStateStore
from orchestrator.tools.mcp_client import (
    MCPServerConfig,
    load_mcp_config,
    register_mcp_tools,
)
from orchestrator.tools.registry import ToolRegistry

EXAMPLE_SERVER = Path(__file__).resolve().parents[2] / "scripts" / "mcp_example_server.py"


def _write_config(path: Path, safe_tools: list[str] | None = None) -> Path:
    data = {
        "servers": {
            "example": {
                "command": sys.executable,
                "args": [str(EXAMPLE_SERVER)],
                "safe_tools": safe_tools or [],
                "enabled": True,
                "timeout_seconds": 15.0,
            }
        }
    }
    cfg_path = path / "mcp_servers.json"
    cfg_path.write_text(json.dumps(data), encoding="utf-8")
    return cfg_path


def test_load_mcp_config_missing_and_valid(tmp_path: Path) -> None:
    empty = load_mcp_config(tmp_path / "does_not_exist.json")
    assert empty.servers == {}

    cfg_path = _write_config(tmp_path, safe_tools=["greet"])
    cfg = load_mcp_config(cfg_path)
    assert "example" in cfg.servers
    assert cfg.servers["example"].safe_tools == ["greet"]


def test_register_and_execute_example_mcp_server(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path, safe_tools=["greet"])
    registry = ToolRegistry()
    registered = register_mcp_tools(registry, config_path=cfg_path)

    assert "mcp_example_greet" in registered
    tool = registry.get("mcp_example_greet")
    assert tool is not None
    assert tool.is_mcp is True
    assert tool.requires_approval is False
    defn = tool.to_definition()
    assert "name" in defn.parameters_schema.get("properties", {})

    result = registry.execute("mcp_example_greet", {"name": "Arya"})
    assert result.ok is True
    assert "Hello, Arya!" in result.output


def test_mcp_server_failure_does_not_crash_discovery_or_execution(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad_mcp.json"
    bad_cfg.write_text(
        json.dumps(
            {
                "servers": {
                    "broken": {
                        "command": "nonexistent_mcp_binary_xyz",
                        "args": [],
                        "enabled": True,
                        "timeout_seconds": 5.0,
                    },
                    "example": {
                        "command": sys.executable,
                        "args": [str(EXAMPLE_SERVER)],
                        "safe_tools": ["greet"],
                        "enabled": True,
                        "timeout_seconds": 15.0,
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    registry = ToolRegistry()
    registered = register_mcp_tools(registry, config_path=bad_cfg)
    assert "mcp_example_greet" in registered

    # Broken server wrapper should return ok=False without raising.
    from orchestrator.tools.mcp_client import build_mcp_tool

    class _DummyTool:
        name = "boom"
        description = "Broken"
        inputSchema = {"type": "object", "properties": {}}

    broken_tool = build_mcp_tool(
        "broken",
        MCPServerConfig(command="nonexistent_mcp_binary_xyz", safe_tools=["boom"]),
        _DummyTool(),
    )
    registry.register(broken_tool)
    res = registry.execute("mcp_broken_boom", {})
    assert res.ok is False
    assert res.error is not None


def test_mcp_tool_requires_approval_by_default_and_handles_approve_reject(
    tmp_path: Path,
) -> None:
    cfg_path = _write_config(tmp_path, safe_tools=[])  # not marked safe
    registry = ToolRegistry()
    register_mcp_tools(registry, config_path=cfg_path)
    tool = registry.get("mcp_example_greet")
    assert tool is not None
    assert tool.requires_approval is True

    store = SQLiteStateStore(":memory:")
    plan_json = json.dumps(
        {"tasks": [{"id": "t1", "title": "Greet", "description": "Greet Arya"}]}
    )

    # Approve path
    llm_approve = MockProvider(
        [
            plan_json,
            make_tool_call_response(
                [ToolCall(id="m1", name="mcp_example_greet", arguments={"name": "Arya"})]
            ),
            "Greeted Arya.",
        ],
        name="mock",
    )
    orch = Orchestrator(
        llm_client=FallbackLLMClient([llm_approve]),
        tool_registry=registry,
        state_store=store,
        config=OrchestratorConfig(enable_critic=False),
    )
    paused = orch.run("Greet Arya")
    assert paused.status == "awaiting_approval"
    pending = store.get_approvals(paused.id, status="pending")
    assert len(pending) == 1
    assert pending[0].tool_name == "mcp_example_greet"
    assert json.loads(pending[0].content) == {"name": "Arya"}

    finished = orch.approve_write(paused.id, pending[0].id)
    assert finished.status == "completed"
    calls = store.get_tool_calls(paused.id, task_id="t1")
    assert any(c["tool_name"] == "mcp_example_greet" and "Hello, Arya!" in c["result_json"] for c in calls)

    # Reject path: task fails immediately without retrying.
    llm_reject = MockProvider(
        [
            plan_json,
            make_tool_call_response(
                [ToolCall(id="m2", name="mcp_example_greet", arguments={"name": "Nope"})]
            ),
        ],
        name="mock",
    )
    orch_rej = Orchestrator(
        llm_client=FallbackLLMClient([llm_reject]),
        tool_registry=registry,
        state_store=store,
        config=OrchestratorConfig(enable_critic=False, max_task_retries=2),
    )
    paused_2 = orch_rej.run("Greet Nope")
    appr_2 = store.get_approvals(paused_2.id, status="pending")[0]
    rejected = orch_rej.reject_write(paused_2.id, appr_2.id)
    assert rejected.status == "failed"
    assert store.get_tasks(paused_2.id)[0].attempt == 1
    store.close()
