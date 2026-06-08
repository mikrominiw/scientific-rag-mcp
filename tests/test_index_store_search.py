# tests/test_index_store_search.py
import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("qdrant_client") is None, reason="qdrant-client not installed"
)

from src.chunk import Chunk
from src.index.config import IndexConfig
from src.index.schema import ChunkEmbedding
from src.index.store import Hit, QdrantStore


def _chunk(idx, book="b"):
    return Chunk(book_id=book, chunk_index=idx, text=f"text {idx}", token_count=2,
                 page_start=1, page_end=1, order_start=0, order_end=1,
                 heading_path=["H"], block_types=["text"], image_refs=[])


def _emb(seed):
    dense = [0.0] * 1024
    dense[seed % 1024] = 1.0
    return ChunkEmbedding(dense=dense, sparse_indices=[seed], sparse_values=[1.0])


def _store():
    s = QdrantStore(IndexConfig(collection="t", in_memory=True))
    s.ensure_collection()
    return s


def test_search_returns_hits_with_payload_and_score():
    s = _store()
    chunks = [_chunk(0), _chunk(1)]
    s.upsert(chunks, [_emb(0), _emb(1)])
    hits = s.search(_emb(0), limit=5)
    assert hits, "expected at least one hit"
    assert all(isinstance(h, Hit) for h in hits)
    assert hits[0].payload["text"].startswith("text")
    assert isinstance(hits[0].score, float)


def test_search_respects_limit():
    s = _store()
    chunks = [_chunk(i) for i in range(4)]
    s.upsert(chunks, [_emb(i) for i in range(4)])
    hits = s.search(_emb(0), limit=2)
    assert len(hits) == 2


def test_search_book_id_filter():
    s = _store()
    s.upsert([_chunk(0, "alpha"), _chunk(1, "beta")], [_emb(0), _emb(1)])
    hits = s.search(_emb(0), limit=10, book_id="beta")
    assert len(hits) == 1
    assert all(h.payload["book_id"] == "beta" for h in hits)


def test_remote_client_built_with_trust_env_false(monkeypatch):
    # A local Qdrant connection must not be routed through a system/HTTP proxy:
    # httpx (qdrant_client) otherwise picks up the Windows WinINET proxy and 503s on
    # the loopback call. The remote client must be built with trust_env=False.
    import qdrant_client

    captured = {}

    class _FakeQdrant:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs

    monkeypatch.setattr(qdrant_client, "QdrantClient", _FakeQdrant)
    QdrantStore(IndexConfig(host="localhost", port=6333, in_memory=False))._c()
    assert captured["kwargs"].get("trust_env") is False
