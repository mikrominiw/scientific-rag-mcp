# src/query/retriever.py
from __future__ import annotations

from abc import ABC, abstractmethod

from .schema import Source


class Retriever(ABC):
    @abstractmethod
    def search(self, question: str, *, top_k: int,
               book_id: str | None = None) -> list[Source]: ...


class HybridRetriever(Retriever):
    """Embeds the question (BGE-M3, as a query) and runs the store's hybrid
    dense+sparse RRF search, mapping each Hit's payload to a numbered Source."""

    def __init__(self, embedder, store) -> None:
        self._embedder = embedder
        self._store = store

    def search(self, question: str, *, top_k: int,
               book_id: str | None = None) -> list[Source]:
        query = self._embedder.embed_texts([question], is_query=True)[0]
        hits = self._store.search(query, limit=top_k, book_id=book_id)
        sources: list[Source] = []
        for i, h in enumerate(hits, start=1):
            p = h.payload
            sources.append(Source(
                n=i,
                book_id=p["book_id"],
                chunk_index=p["chunk_index"],
                page_start=p["page_start"],
                page_end=p["page_end"],
                heading_path=p.get("heading_path", []),
                text=p["text"],
                score=h.score,
            ))
        return sources
