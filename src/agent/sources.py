# src/agent/sources.py
from __future__ import annotations

import json

from src.query.schema import Source


def parse_search_result(raw) -> list[dict]:
    """Normalize one search-tool call's result into a list of fragment dicts
    (same shape as src.mcp.service.search_fragments' output). The exact value
    a LangChain MCP tool wrapper hands back can be the already-parsed list, a
    JSON-encoded string, or (confirmed against a live server) a list of MCP
    content blocks — FastMCP serializes a list-returning tool into one
    TextContent block per element, each block's "text" holding that element's
    JSON. A content block's "text" can also decode to a JSON-encoded list of
    fragments rather than a single one — handle all shapes. Anything else is
    treated as no results rather than raising."""
    if isinstance(raw, list):
        fragments: list[dict] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                try:
                    parsed = json.loads(item["text"])
                except ValueError:
                    continue
                if isinstance(parsed, dict):
                    fragments.append(parsed)
                elif isinstance(parsed, list):
                    fragments.extend(f for f in parsed if isinstance(f, dict))
            else:
                fragments.append(item)
        return fragments
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except ValueError:
            return []
        return [f for f in data if isinstance(f, dict)] if isinstance(data, list) else []
    return []


_REQUIRED_FRAGMENT_KEYS = (
    "book_id", "chunk_index", "page_start", "page_end", "heading_path", "text", "score",
)


def dedupe_sources(search_log: list[dict]) -> list[Source]:
    """Collapse repeated (book_id, chunk_index) fragments — the same chunk can
    surface from more than one search() call across agent rounds — and number
    them 1..N in first-seen order (same convention as HybridRetriever). Fragments
    missing a required key are skipped rather than raising, matching tools_node's
    "no crashed graph on bad MCP data" guardrail."""
    seen: dict[tuple[str, int], Source] = {}
    for frag in search_log:
        if not all(key in frag for key in _REQUIRED_FRAGMENT_KEYS):
            continue
        key = (frag["book_id"], frag["chunk_index"])
        if key in seen:
            continue
        seen[key] = Source(
            n=len(seen) + 1,
            book_id=frag["book_id"],
            chunk_index=frag["chunk_index"],
            page_start=frag["page_start"],
            page_end=frag["page_end"],
            heading_path=frag["heading_path"],
            text=frag["text"],
            score=frag["score"],
        )
    return list(seen.values())
