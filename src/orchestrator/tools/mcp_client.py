"""MCP (Model Context Protocol) client adapter using the official Python SDK."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from orchestrator.tools.registry import Tool, ToolRegistry

logger = logging.getLogger("orchestrator.tools.mcp")

DEFAULT_MCP_CONFIG_PATH = Path("mcp_servers.json")

MCPApprovalCallback = Callable[[str, str, dict[str, Any]], str | None]


class MCPDynamicArgs(BaseModel):
    """Permissive Pydantic model for forwarding dynamic MCP tool arguments."""

    model_config = ConfigDict(extra="allow")


class MCPServerConfig(BaseModel):
    """Configuration for a single local stdio MCP server."""

    command: str = Field(..., min_length=1)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] | None = None
    safe_tools: list[str] = Field(default_factory=list)
    enabled: bool = True
    timeout_seconds: float = Field(default=15.0, gt=0)


class MCPConfig(BaseModel):
    """Root configuration file containing named local MCP servers."""

    servers: dict[str, MCPServerConfig] = Field(default_factory=dict)


def load_mcp_config(path: str | Path = DEFAULT_MCP_CONFIG_PATH) -> MCPConfig:
    """Load and validate MCP server config from JSON; returns empty config if missing."""
    config_path = Path(path)
    if not config_path.exists():
        return MCPConfig()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    return MCPConfig.model_validate(raw)


def _resolve_command(command: str) -> str:
    if command in ("python", "python3"):
        return sys.executable
    return command


async def _list_server_tools_async(server: MCPServerConfig) -> list[Any]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=_resolve_command(server.command),
        args=list(server.args),
        env=server.env,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            response = await session.list_tools()
            return list(response.tools)


async def _call_server_tool_async(
    server: MCPServerConfig,
    tool_name: str,
    arguments: dict[str, Any],
) -> str:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=_resolve_command(server.command),
        args=list(server.args),
        env=server.env,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            parts: list[str] = []
            for block in result.content:
                text = getattr(block, "text", None)
                if text is not None:
                    parts.append(str(text))
                else:
                    parts.append(str(block))
            output = "\n".join(parts)
            if getattr(result, "isError", False):
                raise RuntimeError(output or f"MCP tool '{tool_name}' returned an error.")
            return output


def call_mcp_tool(
    server: MCPServerConfig,
    tool_name: str,
    arguments: dict[str, Any],
) -> str:
    """Invoke a tool on a local stdio MCP server with timeout enforcement."""
    return asyncio.run(
        asyncio.wait_for(
            _call_server_tool_async(server, tool_name, arguments),
            timeout=server.timeout_seconds,
        )
    )


def build_mcp_tool(
    server_name: str,
    server: MCPServerConfig,
    raw_tool: Any,
    *,
    approval_callback: MCPApprovalCallback | None = None,
) -> Tool:
    """Wrap a discovered MCP tool descriptor as a ToolRegistry Tool."""
    raw_name = str(raw_tool.name)
    namespaced = f"mcp_{server_name}_{raw_name}"
    description = str(getattr(raw_tool, "description", "") or f"MCP tool '{raw_name}' on '{server_name}'.")
    input_schema = getattr(raw_tool, "inputSchema", None) or {"type": "object", "properties": {}}
    is_safe = raw_name in server.safe_tools

    def _handler(args: MCPDynamicArgs) -> str:
        payload = args.model_dump()
        if not is_safe and approval_callback is not None:
            cached = approval_callback(namespaced, f"mcp:{server_name}/{raw_name}", payload)
            if cached is not None:
                return cached
        return call_mcp_tool(server, raw_name, payload)

    return Tool(
        name=namespaced,
        description=f"[MCP:{server_name}] {description}",
        args_model=MCPDynamicArgs,
        handler=_handler,
        parameters_schema_override=input_schema,
        requires_approval=not is_safe,
        is_mcp=True,
        metadata={
            "server_name": server_name,
            "server_config": server.model_dump(),
            "raw_tool_name": raw_name,
            "is_safe": is_safe,
        },
    )


def discover_mcp_tools(
    server_name: str,
    server: MCPServerConfig,
    *,
    approval_callback: MCPApprovalCallback | None = None,
) -> list[Tool]:
    """Connect to one stdio MCP server and return its wrapped tools."""
    raw_tools = asyncio.run(
        asyncio.wait_for(
            _list_server_tools_async(server),
            timeout=server.timeout_seconds,
        )
    )
    return [
        build_mcp_tool(server_name, server, raw_tool, approval_callback=approval_callback)
        for raw_tool in raw_tools
    ]


def register_mcp_tools(
    registry: ToolRegistry,
    *,
    config_path: str | Path = DEFAULT_MCP_CONFIG_PATH,
) -> list[str]:
    """Load local MCP servers from config and register their tools without crashing on failures."""
    try:
        config = load_mcp_config(config_path)
    except Exception as exc:
        logger.warning("Failed to load MCP config '%s': %s", config_path, exc)
        return []

    registered: list[str] = []
    for server_name, server in config.servers.items():
        if not server.enabled:
            continue
        try:
            tools = discover_mcp_tools(server_name, server)
        except Exception as exc:
            logger.warning(
                "Skipping MCP server '%s': failed to connect/discover tools: %s",
                server_name,
                exc,
            )
            continue
        for tool in tools:
            if registry.get(tool.name) is not None:
                logger.warning("Skipping duplicate MCP tool '%s'.", tool.name)
                continue
            registry.register(tool)
            registered.append(tool.name)
            logger.info(
                "Registered MCP tool '%s' (server=%s, requires_approval=%s)",
                tool.name,
                server_name,
                tool.requires_approval,
            )
    return registered
