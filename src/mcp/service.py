# src/mcp/service.py
from __future__ import annotations


def _pages(page_start: int, page_end: int) -> str:
    return str(page_start) if page_start == page_end else f"{page_start}–{page_end}"


def search_fragments(retriever, query: str, top_k: int, book_id: str | None,
                     *, max_top_k: int) -> list[dict]:
    """Run the (frozen) retriever and format Sources as citation-ready fragments.
    top_k is clipped to [1, max_top_k]; empty/blank query returns []. No LLM."""
    if not query or not query.strip():
        return []
    k = max(1, min(int(top_k), max_top_k))
    sources = retriever.search(query, top_k=k, book_id=book_id)
    return [
        {
            "book_id": s.book_id,
            "page_start": s.page_start,
            "page_end": s.page_end,
            "pages": _pages(s.page_start, s.page_end),
            "heading_path": s.heading_path,
            "score": s.score,
            "chunk_index": s.chunk_index,
            "text": s.text,
        }
        for s in sources
    ]
