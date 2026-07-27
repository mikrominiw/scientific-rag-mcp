# src/index/__init__.py
from __future__ import annotations

from src.chunk import load_chunks

from .config import IndexConfig
from .embedder import BGEM3Embedder, Embedder, NetworkEmbedder, embedder_from_config
from .schema import ChunkEmbedding
from .store import QdrantStore, VectorStore, point_id

__all__ = [
    "ChunkEmbedding", "Embedder", "BGEM3Embedder", "NetworkEmbedder", "embedder_from_config",
    "VectorStore", "QdrantStore", "IndexConfig",
    "index_chunks", "index_book", "point_id",
]


def _batched(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def index_chunks(chunks, *, embedder=None, store=None, batch_size=12, skip_existing=True):
    """Embed chunks with BGE-M3 (dense+sparse) and upsert them into the vector store.

    Idempotent: deterministic point ids mean re-runs overwrite rather than duplicate.
    With ``skip_existing`` (default), chunks already present are not re-embedded.
    """
    chunks = list(chunks)
    embedder = embedder or BGEM3Embedder()
    store = store or QdrantStore(IndexConfig.from_env_file())
    store.ensure_collection()
    if not chunks:
        return
    if skip_existing:
        have = store.existing_ids([point_id(c) for c in chunks])
        chunks = [c for c in chunks if point_id(c) not in have]
    for batch in _batched(chunks, batch_size):
        embs = embedder.embed_texts([c.text for c in batch])
        store.upsert(batch, embs)


def index_book(book_id, *, cache=None, **kwargs):
    """Convenience: load cached chunks for a book and index them."""
    return index_chunks(load_chunks(book_id, cache=cache), **kwargs)
