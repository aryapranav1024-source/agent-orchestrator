"""Web search tool powered by ddgs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from orchestrator.tools.registry import Tool

SearchFn = Callable[[str, int], list[dict[str, Any]]]


class WebSearchArgs(BaseModel):
    """Input arguments for the web_search tool."""

    query: str = Field(
        ...,
        min_length=1,
        description="REQUIRED non-empty search query string (example: {'query': 'Eiffel Tower height'}).",
    )
    max_results: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of search results to return (1-10).",
    )


def _default_ddgs_search(query: str, max_results: int) -> list[dict[str, Any]]:
    from ddgs import DDGS

    with DDGS() as ddgs:
        return list(ddgs.text(query, max_results=max_results))


def make_web_search_tool(search_fn: SearchFn | None = None) -> Tool:
    """Create a web_search Tool using ddgs (or an injected search function)."""
    backend = search_fn or _default_ddgs_search

    def _run(args: WebSearchArgs) -> str:
        results = backend(args.query, args.max_results)
        if not results:
            return f"No results found for query: {args.query}"

        lines: list[str] = []
        for idx, item in enumerate(results, start=1):
            title = str(item.get("title", "Untitled")).strip()
            url = str(item.get("href") or item.get("url") or "").strip()
            body = str(item.get("body") or item.get("snippet") or "").strip()
            entry = f"{idx}. {title}"
            if url:
                entry += f"\n   URL: {url}"
            if body:
                entry += f"\n   {body}"
            lines.append(entry)
        return "\n".join(lines)

    return Tool(
        name="web_search",
        description=(
            "Search the web using DuckDuckGo (ddgs) and return top results with URLs and snippets. "
            "ALWAYS pass a non-empty 'query' string argument."
        ),
        args_model=WebSearchArgs,
        handler=_run,
    )
