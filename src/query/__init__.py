# src/query/__init__.py
from __future__ import annotations

from .config import QueryConfig, RerankConfig
from .llm import LLMClient, OpenAICompatibleClient
from .prompt import ANSWER_JSON_SCHEMA, build, parse
from .rerank import BGEReranker, ColBERTReranker, Reranker, RerankingRetriever
from .retriever import HybridRetriever, Retriever
from .schema import Answer, Source

__all__ = [
    "answer", "Answer", "Source",
    "Retriever", "HybridRetriever",
    "LLMClient", "OpenAICompatibleClient",
    "QueryConfig", "RerankConfig",
    "Reranker", "BGEReranker", "ColBERTReranker", "RerankingRetriever",
]

_NOT_FOUND = "В источниках ничего релевантного не найдено."


def _maybe_rerank(base, config: RerankConfig):
    """Wrap ``base`` in a RerankingRetriever when reranking is enabled, else return it as-is."""
    if not config.enabled:
        return base
    reranker = BGEReranker(model_name=config.model, device=config.device or None,
                           max_length=config.max_length)
    return RerankingRetriever(base, reranker, fetch_k=config.fetch_k)


def _default_retriever() -> Retriever:
    from src.index import BGEM3Embedder, IndexConfig, QdrantStore

    base = HybridRetriever(BGEM3Embedder(), QdrantStore(IndexConfig.from_env_file()))
    return _maybe_rerank(base, RerankConfig.from_env_file())


def answer(question: str, *, retriever=None, llm=None, config=None,
           top_k=None, book_id=None) -> Answer:
    """Answer a question from the indexed corpus, with source citations.

    Hybrid retrieval (dense+sparse, RRF) -> LLM returns {answer, used_source_ids}
    -> ids mapped back to the cited Sources. ``retriever``/``llm`` are injectable
    (tests pass fakes); defaults read connection/model settings from ``.env``.
    """
    config = config or QueryConfig.from_env_file()
    retriever = retriever or _default_retriever()
    llm = llm or OpenAICompatibleClient(api_key=config.api_key, model=config.model,
                                        base_url=config.base_url)
    k = top_k if top_k is not None else config.top_k

    retrieved = retriever.search(question, top_k=k, book_id=book_id)
    if not retrieved:
        return Answer(question=question, text=_NOT_FOUND, sources=[], retrieved=[])

    system, user = build(question, retrieved)
    raw = llm.complete(system=system, user=user, json_schema=ANSWER_JSON_SCHEMA)
    text, used = parse(raw, retrieved)
    return Answer(question=question, text=text, sources=used, retrieved=retrieved)
