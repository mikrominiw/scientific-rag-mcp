# tests/test_query_integration.py
import importlib.util
from pathlib import Path

import pytest

SMOKE = Path("data/parsed/smoke_3pages")

pytestmark = [
    pytest.mark.skipif(not SMOKE.exists(), reason="parse cache data/parsed/smoke_3pages missing"),
    pytest.mark.skipif(importlib.util.find_spec("FlagEmbedding") is None,
                        reason="FlagEmbedding not installed"),
    pytest.mark.skipif(importlib.util.find_spec("qdrant_client") is None,
                        reason="qdrant-client not installed"),
]


def _load_smoke_pages():
    from src.parse.cache import Cache

    cache = Cache()
    return [cache.load("smoke_3pages", int(jp.stem.split("_")[1]))
            for jp in sorted(SMOKE.glob("page_*.json"))]


class _EchoLLM:
    """Mock LLM: cites the first source and echoes a fixed answer."""

    def complete(self, *, system, user, json_schema=None):
        return '{"answer": "see source", "used_source_ids": [1]}'


def test_end_to_end_retrieval_with_mocked_llm():
    from src.chunk import chunk_pages
    from src.index import index_chunks
    from src.index.config import IndexConfig
    from src.index.embedder import BGEM3Embedder
    from src.index.store import QdrantStore
    from src.query import answer
    from src.query.config import QueryConfig
    from src.query.retriever import HybridRetriever

    chunks = chunk_pages(_load_smoke_pages(), target_tokens=512, max_tokens=1024, overlap_tokens=75)
    assert chunks

    emb = BGEM3Embedder()
    store = QdrantStore(IndexConfig(collection="q_smoke", in_memory=True))
    index_chunks(chunks, embedder=emb, store=store, batch_size=4)

    retriever = HybridRetriever(emb, store)
    a = answer("непрерывность функции", retriever=retriever, llm=_EchoLLM(),
               config=QueryConfig(top_k=5))

    assert a.retrieved, "real hybrid search should return chunks"
    assert all(1 <= s.page_start <= 3 for s in a.retrieved)
    assert a.text == "see source"
    assert [s.n for s in a.sources] == [1]
