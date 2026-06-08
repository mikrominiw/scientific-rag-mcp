# src/mcp/server.py
"""MCP server exposing retrieval (search) without generation. Streamable HTTP.
Run: uv run --no-sync python -m src.mcp.server  (needs Qdrant up + mmwrag indexed).
The retriever (BGE-M3 + cross-encoder) is a lazy singleton — loaded once, reused."""
from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from src.mcp.books import book_catalog
from src.mcp.config import MCPConfig
from src.mcp.service import search_fragments

_cfg = MCPConfig.from_env_file()
mcp = FastMCP("mmwrag-retrieval", host=_cfg.host, port=_cfg.port,
              stateless_http=True, json_response=True)

_retriever = None
_store = None


def _get_retriever():
    global _retriever
    if _retriever is None:
        from src.query import _default_retriever
        _retriever = _default_retriever()
    return _retriever


def _get_store():
    global _store
    if _store is None:
        from src.index import IndexConfig, QdrantStore
        _store = QdrantStore(IndexConfig.from_env_file())
    return _store


@mcp.tool()
def search(query: str, top_k: int = _cfg.default_top_k,
           book_id: str | None = None) -> list[dict]:
    """Search the indexed scientific-literature corpus. Returns relevant fragments
    with citation metadata (book_id, pages, heading_path, score, text). No answer is
    generated — the caller composes the answer. Set book_id to restrict the search to
    one book (use list_books to see available ids/languages); omit it to search all."""
    return search_fragments(_get_retriever(), query, top_k, book_id,
                            max_top_k=_cfg.max_top_k)


@mcp.tool()
def list_books() -> list[dict]:
    """List the books currently in the index: book_id, title, language, chunk count.
    Use the book_id with search() to route a query to a specific book/language."""
    return book_catalog(_get_store())


def main() -> None:
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
