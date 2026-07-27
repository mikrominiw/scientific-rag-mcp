# tests/test_index_embedder.py
import time
from concurrent.futures import ThreadPoolExecutor

from src.index.embedder import BGEM3Embedder, Embedder, lexical_weights_to_sparse
from src.index.schema import ChunkEmbedding


def test_lexical_weights_to_sparse_basic():
    idx, val = lexical_weights_to_sparse({"5": 0.9, "10": 0.1})
    assert idx == [5, 10]
    assert val == [0.9, 0.1]


def test_lexical_weights_to_sparse_drops_zeros():
    idx, val = lexical_weights_to_sparse({"5": 0.0, "10": 0.3})
    assert idx == [10]
    assert val == [0.3]


class _Fake(Embedder):
    def embed_texts(self, texts, *, is_query=False):
        return [ChunkEmbedding(dense=[float(len(t))], sparse_indices=[0], sparse_values=[1.0])
                for t in texts]


def test_embedder_subclass_usable():
    out = _Fake().embed_texts(["ab", "abc"])
    assert [e.dense[0] for e in out] == [2.0, 3.0]


def test_embedder_abc_embed_colbert_default_raises():
    from src.index.embedder import Embedder

    class Bare(Embedder):
        def embed_texts(self, texts, *, is_query=False):
            return []

    import pytest
    with pytest.raises(NotImplementedError):
        Bare().embed_colbert(["x"])


def test_bgem3embedder_encode_calls_are_serialized(monkeypatch):
    """Regression guard: even after model construction is serialized, calling
    the same loaded model's .encode() concurrently from multiple threads
    segfaulted (observed with a real BGEM3FlagModel on a 6GB GPU running
    notebooks/observability_report.py with a ThreadPoolExecutor) -- the actual
    forward pass must also be serialized, not just the lazy model load."""
    in_flight = []
    max_concurrent = []

    class _FakeModel:
        def encode(self, texts, **kwargs):
            in_flight.append(1)
            max_concurrent.append(len(in_flight))
            time.sleep(0.05)  # widen the race window
            in_flight.pop()
            return {"dense_vecs": [[0.0] for _ in texts], "lexical_weights": [{} for _ in texts]}

    embedder = BGEM3Embedder(device="cpu")
    embedder._model = _FakeModel()  # skip _ensure(), test encode()'s own lock directly

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: embedder.embed_texts(["x"]), range(4)))

    assert max(max_concurrent) == 1


def test_bgem3embedder_ensure_is_thread_safe_under_concurrent_first_calls(monkeypatch):
    """Regression guard: concurrent first calls (e.g. multiple gold questions
    processed via a ThreadPoolExecutor in notebooks/observability_report.py, or
    a multi-threaded web server) each raced past the unlocked `_model is None`
    check and built their own BGEM3FlagModel at the same time -- multiple full
    model loads on one GPU, observed to segfault the process."""
    build_calls = []

    class _FakeModel:
        def __init__(self, *a, **kw):
            time.sleep(0.1)  # widen the race window so an unlocked bug reliably shows up
            build_calls.append(1)

    monkeypatch.setattr("FlagEmbedding.BGEM3FlagModel", _FakeModel, raising=False)

    embedder = BGEM3Embedder(device="cpu")  # explicit device avoids the torch.cuda.is_available() branch

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [f.result() for f in [pool.submit(embedder._ensure) for _ in range(4)]]

    assert len(build_calls) == 1
    assert all(r is results[0] for r in results)


import httpx

from src.embed_service.config import EmbedServiceConfig
from src.index.embedder import NetworkEmbedder, embedder_from_config


def test_network_embedder_posts_to_embed_and_parses_response():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/embed"
        import json

        payload = json.loads(request.read())
        assert payload == {"texts": ["a", "b"], "is_query": True}
        return httpx.Response(200, json={"embeddings": [
            {"dense": [0.1, 0.2], "sparse_indices": [1], "sparse_values": [0.5]},
            {"dense": [0.3, 0.4], "sparse_indices": [], "sparse_values": []},
        ]})

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test")
    embedder = NetworkEmbedder(client=client)
    out = embedder.embed_texts(["a", "b"], is_query=True)
    assert out[0].dense == [0.1, 0.2]
    assert out[0].sparse_indices == [1]
    assert out[0].sparse_values == [0.5]
    assert out[1].sparse_indices == []


def test_network_embedder_embed_colbert_not_implemented():
    import pytest

    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    embedder = NetworkEmbedder(client=client)
    with pytest.raises(NotImplementedError):
        embedder.embed_colbert(["x"])


def test_embedder_from_config_returns_network_when_enabled():
    cfg = EmbedServiceConfig(enabled=True, host="h", port=1234)
    e = embedder_from_config(cfg)
    assert isinstance(e, NetworkEmbedder)
    assert e._host == "h"
    assert e._port == 1234


def test_embedder_from_config_returns_local_when_disabled():
    e = embedder_from_config(EmbedServiceConfig(enabled=False))
    assert isinstance(e, BGEM3Embedder)


def test_network_embedder_default_timeout_is_generous():
    embedder = NetworkEmbedder(host="h", port=1234)
    client = embedder._c()
    assert client.timeout.read == 120.0
