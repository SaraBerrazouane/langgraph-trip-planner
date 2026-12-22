"""Web search wrapper built on langchain-tavily."""

from __future__ import annotations

import logging
import os
from typing import Any

from dotenv import load_dotenv
from langchain_tavily import TavilySearch

load_dotenv()
logger = logging.getLogger(__name__)


def get_tavily_search_tool(max_results: int = 5, search_depth: str = "basic") -> TavilySearch | None:
    """Return a TavilySearch tool, or None if TAVILY_API_KEY is missing."""
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        logger.warning("TAVILY_API_KEY is not set; web search will return fallback guidance.")
        return None
    return TavilySearch(
        max_results=max_results,
        topic="general",
        search_depth=search_depth,
        include_answer=True,
        tavily_api_key=api_key,
    )


def format_tavily_results(payload: Any) -> tuple[str, list[dict[str, str]]]:
    """Format TavilySearch output into text context and source links."""
    if not payload:
        return "No web search results returned.", []

    text_blocks: list[str] = []
    sources: list[dict[str, str]] = []

    if isinstance(payload, dict):
        answer = (payload.get("answer") or "").strip()
        if answer:
            text_blocks.append(f"Quick Summary: {answer}")

        results = payload.get("results") or []
        for idx, item in enumerate(results, start=1):
            if not isinstance(item, dict):
                continue
            title = (item.get("title") or "Untitled source").strip()
            url = (item.get("url") or "").strip()
            content = (item.get("content") or "").strip().replace("\n", " ")
            if len(content) > 360:
                content = content[:357] + "..."
            text_blocks.append(f"{idx}. {title}\n   {content}\n   Source: {url}")
            if url:
                sources.append({"title": title, "url": url})
    elif isinstance(payload, list):
        for idx, item in enumerate(payload, start=1):
            if isinstance(item, dict):
                title = (item.get("title") or "Source").strip()
                url = (item.get("url") or "").strip()
                content = (item.get("content") or "").strip().replace("\n", " ")[:360]
                text_blocks.append(f"{idx}. {title}\n   {content}\n   Source: {url}")
                if url:
                    sources.append({"title": title, "url": url})
    else:
        text_blocks.append(str(payload))

    return ("\n\n".join(text_blocks) if text_blocks else "No web results found."), sources


def tavily_web_search(
    query: str,
    max_results: int = 5,
    search_depth: str = "basic",
) -> tuple[str, list[dict[str, str]]]:
    """Run a Tavily web search and return (formatted_text, sources)."""
    tool = get_tavily_search_tool(max_results=max_results, search_depth=search_depth)
    if tool is None:
        return (
            f"Web search skipped for '{query}' (add TAVILY_API_KEY in .env for live results).",
            [],
        )
    try:
        raw = tool.invoke({"query": query})
        return format_tavily_results(raw)
    except Exception as exc:
        logger.warning("Tavily search failed for '%s': %s", query, exc)
        return (f"Live web search encountered a temporary error for '{query}'.", [])
