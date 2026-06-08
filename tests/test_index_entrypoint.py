# tests/test_index_entrypoint.py
import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("qdrant_client") is None, reason="qdrant-client not installed"
)

from src.chunk import Chunk
from src.index import index_chunks
from src.index.config import IndexConfig
from src.index.embedder import Embedder
from src.index.schema import ChunkEmbedding
from src.index.store import QdrantStore


class FakeEmbedder(Embedder):
    def __init__(self):
        self.calls = 0

    def embed_texts(self, texts, *, is_query=False):
        self.calls += 1
        return [ChunkEmbedding(dense=[0.1] * 1024, sparse_indices=[1], sparse_values=[1.0])
                for _ in texts]


def _chunk(idx):
    return Chunk(book_id="b", chunk_index=idx, text=f"t{idx}", token_count=1,
                 page_start=1, page_end=1, order_start=0, order_end=0)


def _store():
    return QdrantStore(IndexConfig(collection="t", in_memory=True))


def test_index_chunks_writes_all_in_batches():
    s, emb = _store(), FakeEmbedder()
    index_chunks([_chunk(i) for i in range(5)], embedder=emb, store=s, batch_size=2)
    assert s._c().count("t").count == 5
    assert emb.calls == 3  # batches of 2,2,1


def test_skip_existing_avoids_reembedding():
    s, emb = _store(), FakeEmbedder()
    chunks = [_chunk(i) for i in range(3)]
    index_chunks(chunks, embedder=emb, store=s, batch_size=10)
    calls_after_first = emb.calls
    index_chunks(chunks, embedder=emb, store=s, batch_size=10)  # all exist now
    assert emb.calls == calls_after_first
    assert s._c().count("t").count == 3


def test_skip_existing_false_reembeds():
    s, emb = _store(), FakeEmbedder()
    chunks = [_chunk(i) for i in range(2)]
    index_chunks(chunks, embedder=emb, store=s, batch_size=10)
    calls = emb.calls
    index_chunks(chunks, embedder=emb, store=s, batch_size=10, skip_existing=False)
    assert emb.calls > calls


def test_empty_chunks_is_noop():
    s, emb = _store(), FakeEmbedder()
    index_chunks([], embedder=emb, store=s)
    assert emb.calls == 0
    assert s._c().count("t").count == 0
