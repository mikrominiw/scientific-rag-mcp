# tests/test_index_store.py
import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("qdrant_client") is None, reason="qdrant-client not installed"
)

from src.chunk import Chunk
from src.index.config import IndexConfig
from src.index.schema import ChunkEmbedding
from src.index.store import QdrantStore, point_id


def _chunk(idx):
    return Chunk(book_id="b", chunk_index=idx, text=f"text {idx}", token_count=2,
                 page_start=1, page_end=1, order_start=0, order_end=1,
                 heading_path=["H"], block_types=["text"], image_refs=[])


def _emb():
    return ChunkEmbedding(dense=[0.1] * 1024, sparse_indices=[1, 2], sparse_values=[0.5, 0.7])


def _store():
    s = QdrantStore(IndexConfig(collection="t", in_memory=True))
    s.ensure_collection()
    return s


def test_point_id_deterministic_and_unique():
    assert point_id(_chunk(0)) == point_id(_chunk(0))
    assert point_id(_chunk(0)) != point_id(_chunk(1))


def test_upsert_then_existing_ids():
    s = _store()
    chunks = [_chunk(0), _chunk(1)]
    s.upsert(chunks, [_emb(), _emb()])
    ids = [point_id(c) for c in chunks]
    assert s.existing_ids(ids) == set(ids)


def test_existing_ids_empty_before_upsert():
    s = _store()
    assert s.existing_ids([point_id(_chunk(0))]) == set()


def test_upsert_idempotent_by_id():
    s = _store()
    c = _chunk(0)
    s.upsert([c], [_emb()])
    s.upsert([c], [_emb()])
    assert s._c().count("t").count == 1


def test_payload_roundtrip():
    s = _store()
    c = _chunk(3)
    s.upsert([c], [_emb()])
    rec = s._c().retrieve("t", ids=[point_id(c)], with_payload=True)[0]
    assert rec.payload["text"] == "text 3"
    assert rec.payload["page_start"] == 1
    assert rec.payload["heading_path"] == ["H"]
