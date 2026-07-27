# src/query/__init__.py
from __future__ import annotations

import dataclasses
import threading
from collections.abc import Callable

from src.observability import traced, update_current_span

from .config import ContextConfig, LLMReliabilityConfig, QueryConfig, RerankConfig
from .context import ContextBuilder, TokenBudgetContextBuilder
from .llm import (
    LLMClient,
    OpenAICompatibleClient,
    RetryingLLMClient,
    default_llm_client,
    llm_client_from_config,
)
from .prompt import ANSWER_JSON_SCHEMA, build, parse
from .rerank import BGEReranker, ColBERTReranker, NetworkReranker, Reranker, RerankingRetriever
from .retriever import HybridRetriever, Retriever
from .schema import Answer, Source

__all__ = [
    "answer", "Answer", "Source",
    "Retriever", "HybridRetriever",
    "LLMClient", "OpenAICompatibleClient", "RetryingLLMClient", "default_llm_client",
    "llm_client_from_config",
    "QueryConfig", "RerankConfig", "LLMReliabilityConfig",
    "Reranker", "BGEReranker", "ColBERTReranker", "NetworkReranker", "RerankingRetriever",
    "ContextBuilder", "TokenBudgetContextBuilder", "ContextConfig",
]

_NOT_FOUND = "В источниках ничего релевантного не найдено."


def _maybe_rerank(base, config: RerankConfig, embed_service_config=None):
    """Wrap ``base`` in a RerankingRetriever when reranking is enabled, else
    return it as-is. ``embed_service_config`` (an EmbedServiceConfig; kept
    untyped-by-default here so existing callers that don't pass it keep
    working unchanged) selects between the local BGEReranker and a
    NetworkReranker calling src.embed_service."""
    if not config.enabled:
        return base
    from src.embed_service.config import EmbedServiceConfig
    from src.query.rerank import reranker_from_config

    esc = embed_service_config or EmbedServiceConfig()
    reranker = reranker_from_config(esc, model_name=config.model, device=config.device or None,
                                    max_length=config.max_length)
    return RerankingRetriever(base, reranker, fetch_k=config.fetch_k)


def _maybe_build_context(sources: list, config: ContextConfig):
    """Pass ``sources`` through a TokenBudgetContextBuilder when context
    optimization is enabled, else return them as-is."""
    if not config.enabled:
        return sources
    builder = TokenBudgetContextBuilder(budget=config.token_budget)
    return builder.build(sources)


def _source_summary(sources: list) -> list[dict]:
    """Compact JSON-serializable summary of retrieved Sources for progress
    events -- full text/heading_path go out only in the final "answer" event,
    keeping intermediate SSE payloads small."""
    return [
        {"book_id": s.book_id, "page_start": s.page_start, "page_end": s.page_end, "score": s.score}
        for s in sources
    ]


def _answer_to_dict(a: Answer) -> dict:
    return dataclasses.asdict(a)


_default_retriever_singleton: Retriever | None = None
_default_retriever_lock = threading.Lock()


def _default_retriever() -> Retriever:
    """Lazy singleton: BGE-M3 embedder + reranker are expensive to load, so build
    the default retriever once per process and reuse it across calls to ``answer``.
    Double-checked locking: without the lock, concurrent first calls (e.g. a
    thread pool of callers, or a multi-threaded web server) each race past the
    unlocked check and build their own embedder/reranker at the same time --
    multiple full model loads on one GPU, observed to segfault the process.
    When EMBED_SERVICE_ENABLED is set, the embedder/reranker are NetworkEmbedder/
    NetworkReranker calling src.embed_service instead of loading BGE-M3/the
    cross-encoder locally -- see src/embed_service/ and ARCHITECTURE.md."""
    global _default_retriever_singleton
    if _default_retriever_singleton is None:
        with _default_retriever_lock:
            if _default_retriever_singleton is None:
                from src.embed_service.config import EmbedServiceConfig
                from src.index import IndexConfig, QdrantStore
                from src.index.embedder import embedder_from_config

                esc = EmbedServiceConfig.from_env_file()
                base = HybridRetriever(embedder_from_config(esc), QdrantStore(IndexConfig.from_env_file()))
                _default_retriever_singleton = _maybe_rerank(base, RerankConfig.from_env_file(), esc)
    return _default_retriever_singleton


@traced("retrieval")
def _traced_search(retriever, question: str, *, top_k: int, book_id: str | None):
    retrieved = retriever.search(question, top_k=top_k, book_id=book_id)
    update_current_span(metadata={"top_k": top_k, "book_id": book_id, "n_results": len(retrieved)})
    return retrieved


@traced("context_build")
def _traced_context_build(retrieved: list, context_builder, config: ContextConfig):
    if context_builder is not None:
        context_sources = context_builder.build(retrieved)
    else:
        context_sources = _maybe_build_context(retrieved, config)
    update_current_span(metadata={"n_before": len(retrieved), "n_after": len(context_sources)})
    return context_sources


@traced("llm_call")
def _traced_llm_call(llm, **kwargs):
    return llm.complete(**kwargs)


@traced("answer")
def answer(question: str, *, retriever=None, llm=None, config=None,
           top_k=None, book_id=None, context_builder=None,
           on_event: Callable[[str, dict], None] | None = None) -> Answer:
    """Answer a question from the indexed corpus, with source citations.

    Hybrid retrieval (dense+sparse, RRF) -> optional context optimization
    (token budget, dedup, reordering) -> LLM returns {answer, used_source_ids}
    -> ids mapped back to the cited Sources. ``retriever``/``llm``/``context_builder``
    are injectable (tests pass fakes); defaults read connection/model settings from
    ``.env``. Passing ``context_builder`` explicitly always runs it, bypassing the
    ``CONTEXT_ENABLED`` .env flag -- intended for test injection, not as a
    production toggle. ``on_event(name, data)``, when given, is called
    synchronously after each stage ("retrieval", "context", "answer") with a
    JSON-serializable payload -- this is how src.serve streams progress over
    SSE without answer() itself knowing about HTTP.
    """
    config = config or QueryConfig.from_env_file()
    retriever = retriever or _default_retriever()
    llm = llm or llm_client_from_config(config)
    k = top_k if top_k is not None else config.top_k

    retrieved = _traced_search(retriever, question, top_k=k, book_id=book_id)
    if on_event:
        on_event("retrieval", {"n_results": len(retrieved), "sources": _source_summary(retrieved)})
    if not retrieved:
        result = Answer(question=question, text=_NOT_FOUND, sources=[], retrieved=[])
        if on_event:
            on_event("answer", _answer_to_dict(result))
        return result

    context_sources = _traced_context_build(retrieved, context_builder, ContextConfig.from_env_file())
    if on_event:
        on_event("context", {"n_before": len(retrieved), "n_after": len(context_sources)})

    system, user = build(question, context_sources)
    raw = _traced_llm_call(llm, system=system, user=user, json_schema=ANSWER_JSON_SCHEMA)
    text, used = parse(raw, context_sources)
    result = Answer(question=question, text=text, sources=used, retrieved=retrieved,
                    context=context_sources)
    if on_event:
        on_event("answer", _answer_to_dict(result))
    return result
