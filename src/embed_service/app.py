# src/embed_service/app.py
"""Embedding/reranker microservice: wraps the existing BGEM3Embedder/
BGEReranker behind HTTP so MCP server and the serve app can share one
GPU-resident model process instead of each loading their own copy. Run:
    uv run --no-sync python -m src.embed_service.app
"""
from __future__ import annotations

from fastapi import FastAPI

from .config import EmbedServiceConfig
from .schemas import EmbedRequest, EmbedResponse, RerankRequest, RerankResponse

app = FastAPI(title="MMWRAG embed/rerank service")


def _default_embedder():
    from src.index.embedder import BGEM3Embedder

    return BGEM3Embedder()


def _default_reranker():
    from src.query.rerank import BGEReranker

    return BGEReranker()


# Plain attributes on app.state, not FastAPI Depends: swapped out by tests
# (fakes), point at the real models in production. Same pattern as
# src/serve/app.py's answer_fn/agent_stream_fn.
app.state.embedder = _default_embedder()
app.state.reranker = _default_reranker()


@app.get("/healthz")
def healthz() -> dict:
    """Liveness only -- no external dependency (unlike src.serve's /readyz,
    which pings Qdrant) for this service to check."""
    return {"status": "ok"}


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest) -> EmbedResponse:
    out = app.state.embedder.embed_texts(req.texts, is_query=req.is_query)
    return EmbedResponse(embeddings=[
        {"dense": e.dense, "sparse_indices": e.sparse_indices, "sparse_values": e.sparse_values}
        for e in out
    ])


@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest) -> RerankResponse:
    scores = app.state.reranker.score(req.query, req.passages)
    return RerankResponse(scores=scores)


def main() -> None:
    import uvicorn

    cfg = EmbedServiceConfig.from_env_file()
    uvicorn.run(app, host=cfg.host, port=cfg.port)


if __name__ == "__main__":
    main()
