"""Tests for orchestrator.tools.web_search."""

from __future__ import annotations

from orchestrator.tools.registry import ToolRegistry
from orchestrator.tools.web_search import make_web_search_tool


def test_web_search_formats_results() -> None:
    def fake_search(query: str, max_results: int) -> list[dict[str, str]]:
        assert query == "python"
        assert max_results == 2
        return [
            {"title": "Python.org", "href": "https://python.org", "body": "Official site"},
            {"title": "Docs", "href": "https://docs.python.org", "body": "Reference docs"},
        ]

    registry = ToolRegistry()
    registry.register(make_web_search_tool(search_fn=fake_search))
    res = registry.execute("web_search", {"query": "python", "max_results": 2})

    assert res.ok is True
    assert "1. Python.org" in res.output
    assert "https://python.org" in res.output
    assert "2. Docs" in res.output


def test_web_search_empty_results() -> None:
    registry = ToolRegistry()
    registry.register(make_web_search_tool(search_fn=lambda q, n: []))
    res = registry.execute("web_search", {"query": "nothinghere"})

    assert res.ok is True
    assert "No results found" in res.output


def test_web_search_schema_clearly_requires_query() -> None:
    tool = make_web_search_tool(search_fn=lambda q, n: [])
    defn = tool.to_definition()
    assert "query" in defn.parameters_schema.get("required", [])
    assert "query" in defn.description.lower()
    assert "REQUIRED" in defn.parameters_schema["properties"]["query"]["description"]


def test_web_search_handles_backend_error() -> None:
    def failing(query: str, max_results: int) -> list[dict[str, str]]:
        raise ConnectionError("network down")

    registry = ToolRegistry()
    registry.register(make_web_search_tool(search_fn=failing))
    res = registry.execute("web_search", {"query": "test"})

    assert res.ok is False
    assert "network down" in (res.error or "")
