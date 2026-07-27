# tests/test_index_integration.py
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


def test_index_and_hybrid_query_smoke():
    from qdrant_client import models

    from src.chunk import chunk_pages
    from src.index import index_chunks
    from src.index.config import IndexConfig
    from src.index.embedder import BGEM3Embedder
    from src.index.store import QdrantStore

    chunks = chunk_pages(_load_smoke_pages(), target_tokens=512, max_tokens=1024, overlap_tokens=75)
    assert chunks, "expected chunks from smoke pages"

    emb = BGEM3Embedder()
    store = QdrantStore(IndexConfig(collection="smoke", in_memory=True))
    index_chunks(chunks, embedder=emb, store=store, batch_size=4)

    # every chunk landed
    assert store._c().count("smoke").count == len(chunks)

    # a hybrid (dense + sparse, RRF) query returns something with usable payload
    q = emb.embed_texts(["непрерывность функции"], is_query=True)[0]
    hits = store._c().query_points(
        "smoke",
        prefetch=[
            models.Prefetch(query=q.dense, using="dense", limit=10),
            models.Prefetch(
                query=models.SparseVector(indices=q.sparse_indices, values=q.sparse_values),
                using="sparse", limit=10,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=5,
    ).points

    assert len(hits) >= 1
    assert hits[0].payload["text"].strip()
    assert 1 <= hits[0].payload["page_start"] <= 3
