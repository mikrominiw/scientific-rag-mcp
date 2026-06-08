# src/mcp/books.py
from __future__ import annotations

# Human-facing metadata not stored in the Qdrant payload (which has only book_id,
# pages, text...). Keep this small registry as the source of titles/languages.
BOOK_REGISTRY: dict[str, dict[str, str]] = {
    "zorich_v1": {"title": "Zorich — Mathematical Analysis I", "language": "ru"},
    "zorich_v2": {"title": "Zorich — Mathematical Analysis II", "language": "ru"},
    "lebl": {"title": "Lebl — Basic Analysis I", "language": "en"},
}


def book_catalog(store, registry: dict[str, dict[str, str]] = BOOK_REGISTRY) -> list[dict]:
    """Books that are actually indexed: registry entries with count(book_id) > 0,
    annotated with title/language and the chunk count. ``store`` needs ``count(book_id)``."""
    out: list[dict] = []
    for book_id, meta in registry.items():
        n = store.count(book_id)
        if n > 0:
            out.append({
                "book_id": book_id,
                "title": meta["title"],
                "language": meta["language"],
                "chunks": n,
            })
    return out
