from fastapi.testclient import TestClient

from src.index.schema import ChunkEmbedding


class FakeEmbedder:
    def embed_texts(self, texts, *, is_query=False):
        return [ChunkEmbedding(dense=[float(len(t))], sparse_indices=[0], sparse_values=[1.0])
                for t in texts]


class FakeReranker:
    def score(self, query, passages):
        return [float(len(p)) for p in passages]


def test_healthz_returns_ok():
    from src.embed_service.app import app

    client = TestClient(app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_embed_endpoint_returns_dense_and_sparse():
    from src.embed_service.app import app

    app.state.embedder = FakeEmbedder()
    client = TestClient(app)
    resp = client.post("/embed", json={"texts": ["ab", "abc"], "is_query": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["embeddings"][0]["dense"] == [2.0]
    assert body["embeddings"][1]["dense"] == [3.0]
    assert body["embeddings"][0]["sparse_indices"] == [0]
    assert body["embeddings"][0]["sparse_values"] == [1.0]


def test_rerank_endpoint_returns_scores():
    from src.embed_service.app import app

    app.state.reranker = FakeReranker()
    client = TestClient(app)
    resp = client.post("/rerank", json={"query": "q", "passages": ["a", "bb", "ccc"]})
    assert resp.status_code == 200
    assert resp.json()["scores"] == [1.0, 2.0, 3.0]
