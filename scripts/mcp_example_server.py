"""Harmless local MCP example server using the official FastMCP SDK."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("ExampleServer")


@mcp.tool()
def greet(name: str) -> str:
    """Return a friendly greeting for the given name."""
    cleaned = name.strip() or "world"
    return f"Hello, {cleaned}! Greeting from the local MCP example server."


if __name__ == "__main__":
    mcp.run(transport="stdio")
