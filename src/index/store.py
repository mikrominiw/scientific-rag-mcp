# src/index/store.py
from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.chunk import Chunk

from .config import IndexConfig
from .schema import ChunkEmbedding

DENSE_SIZE = 1024
_NAMESPACE = uuid.UUID("f6e8a3d2-1c4b-4e7a-9f01-2b3c4d5e6f70")


def point_id(chunk: Chunk) -> str:
    """Deterministic Qdrant point id for a chunk → idempotent upserts."""
    return str(uuid.uuid5(_NAMESPACE, f"{chunk.book_id}:{chunk.chunk_index}"))


def _payload(chunk: Chunk) -> dict:
    return {
        "text": chunk.text,
        "book_id": chunk.book_id,
        "chunk_index": chunk.chunk_index,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "order_start": chunk.order_start,
        "order_end": chunk.order_end,
        "heading_path": chunk.heading_path,
        "block_types": chunk.block_types,
        "image_refs": chunk.image_refs,
    }


@dataclass
class Hit:
    """A single search result: similarity/fusion score + the chunk payload.
    Keeps the query layer independent of qdrant_client's own types."""

    score: float
    payload: dict


class VectorStore(ABC):
    @abstractmethod
    def ensure_collection(self) -> None: ...

    @abstractmethod
    def existing_ids(self, ids: list[str]) -> set[str]: ...

    @abstractmethod
    def upsert(self, chunks: list[Chunk], embeddings: list[ChunkEmbedding]) -> None: ...

    @abstractmethod
    def search(self, query: ChunkEmbedding, *, limit: int,
               book_id: str | None = None) -> list[Hit]: ...


class QdrantStore(VectorStore):
    def __init__(self, config: IndexConfig, client=None) -> None:
        self.config = config
        self._client = client

    def _c(self):
        if self._client is None:
            from qdrant_client import QdrantClient  # heavy import, deferred

            # trust_env=False: a (local) Qdrant connection must never be routed through a
            # system/HTTP proxy. On Windows, httpx picks up the WinINET system proxy via
            # urllib.getproxies() even with no *_PROXY env vars set, and ignores the
            # <local> bypass list — so a proxy (e.g. v2ray on 127.0.0.1) hijacks the
            # loopback call and returns 503. Bypassing env/system proxy fixes it.
            self._client = (
                QdrantClient(":memory:")
                if self.config.in_memory
                else QdrantClient(host=self.config.host, port=self.config.port,
                                  trust_env=False)
            )
        return self._client

    def ensure_collection(self) -> None:
        from qdrant_client import models

        client = self._c()
        if client.collection_exists(self.config.collection):
            return
        client.create_collection(
            collection_name=self.config.collection,
            vectors_config={"dense": models.VectorParams(size=DENSE_SIZE,
                                                         distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )

    def existing_ids(self, ids: list[str]) -> set[str]:
        if not ids:
            return set()
        recs = self._c().retrieve(self.config.collection, ids=ids,
                                  with_payload=False, with_vectors=False)
        return {str(r.id) for r in recs}

    def upsert(self, chunks: list[Chunk], embeddings: list[ChunkEmbedding]) -> None:
        from qdrant_client import models

        points = [
            models.PointStruct(
                id=point_id(ch),
                vector={
                    "dense": e.dense,
                    "sparse": models.SparseVector(indices=e.sparse_indices, values=e.sparse_values),
                },
                payload=_payload(ch),
            )
            for ch, e in zip(chunks, embeddings)
        ]
        self._c().upsert(collection_name=self.config.collection, points=points)

    def search(self, query: ChunkEmbedding, *, limit: int,
               book_id: str | None = None) -> list[Hit]:
        from qdrant_client import models

        flt = None
        if book_id is not None:
            flt = models.Filter(must=[models.FieldCondition(
                key="book_id", match=models.MatchValue(value=book_id))])
        res = self._c().query_points(
            self.config.collection,
            prefetch=[
                models.Prefetch(query=query.dense, using="dense", limit=limit, filter=flt),
                models.Prefetch(
                    query=models.SparseVector(indices=query.sparse_indices,
                                              values=query.sparse_values),
                    using="sparse", limit=limit, filter=flt,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        ).points
        return [Hit(score=float(p.score), payload=p.payload) for p in res]

    def count(self, book_id: str | None = None) -> int:
        from qdrant_client import models

        flt = None
        if book_id is not None:
            flt = models.Filter(must=[models.FieldCondition(
                key="book_id", match=models.MatchValue(value=book_id))])
        return self._c().count(self.config.collection, count_filter=flt, exact=True).count
