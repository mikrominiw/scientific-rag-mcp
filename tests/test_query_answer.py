# tests/test_query_answer.py
from concurrent.futures import ThreadPoolExecutor

import src.query as query_mod
from src.query import answer
from src.query.config import QueryConfig
from src.query.schema import Source


class FakeRetriever:
    def __init__(self, sources):
        self._sources = sources
        self.last_top_k = None
        self.last_book_id = "unset"

    def search(self, question, *, top_k, book_id=None):
        self.last_top_k = top_k
        self.last_book_id = book_id
        return self._sources


class FakeLLM:
    def __init__(self, raw):
        self._raw = raw
        self.called = False

    def complete(self, *, system, user, json_schema=None):
        self.called = True
        return self._raw


def _src(n):
    return Source(n=n, book_id="b", chunk_index=n, page_start=n, page_end=n,
                  heading_path=[], text=f"body {n}", score=1.0)


def test_answer_maps_citations_and_keeps_retrieved():
    retr = FakeRetriever([_src(1), _src(2), _src(3)])
    llm = FakeLLM('{"answer": "итог", "used_source_ids": [2]}')
    a = answer("вопрос?", retriever=retr, llm=llm, config=QueryConfig(top_k=3))
    assert a.text == "итог"
    assert [s.n for s in a.sources] == [2]
    assert [s.n for s in a.retrieved] == [1, 2, 3]
    assert [s.n for s in a.context] == [1, 2, 3]  # no context_builder -> passthrough
    assert retr.last_top_k == 3


def test_answer_short_circuits_when_nothing_found():
    retr = FakeRetriever([])
    llm = FakeLLM('{"answer": "should not be used", "used_source_ids": []}')
    a = answer("вопрос?", retriever=retr, llm=llm, config=QueryConfig())
    assert llm.called is False
    assert a.sources == [] and a.retrieved == []
    assert "не найдено" in a.text.lower()


def test_explicit_top_k_overrides_config():
    retr = FakeRetriever([_src(1)])
    llm = FakeLLM('{"answer": "x", "used_source_ids": [1]}')
    answer("q", retriever=retr, llm=llm, config=QueryConfig(top_k=8), top_k=2)
    assert retr.last_top_k == 2


def test_book_id_forwarded():
    retr = FakeRetriever([_src(1)])
    llm = FakeLLM('{"answer": "x", "used_source_ids": [1]}')
    answer("q", retriever=retr, llm=llm, config=QueryConfig(), book_id="zorich")
    assert retr.last_book_id == "zorich"


def test_default_retriever_is_built_once_and_reused(monkeypatch):
    monkeypatch.setattr(query_mod, "_default_retriever_singleton", None)
    build_calls = []

    def fake_maybe_rerank(base, config, embed_service_config=None):
        build_calls.append(base)
        return base

    monkeypatch.setattr(query_mod, "_maybe_rerank", fake_maybe_rerank)
    monkeypatch.setattr(
        "src.index.embedder.BGEM3Embedder", lambda: "embedder", raising=False,
    )
    monkeypatch.setattr(
        "src.index.QdrantStore", lambda config: "store", raising=False,
    )
    monkeypatch.setattr(
        "src.index.IndexConfig.from_env_file", classmethod(lambda cls: "config"),
        raising=False,
    )

    first = query_mod._default_retriever()
    second = query_mod._default_retriever()

    assert first is second
    assert len(build_calls) == 1


def test_default_retriever_is_thread_safe_under_concurrent_first_calls(monkeypatch):
    """Regression guard: notebooks/observability_report.py running gold
    questions through a ThreadPoolExecutor segfaulted because concurrent
    threads each raced past the unlocked `is None` check and built their own
    BGEM3Embedder/reranker at the same time (multiple full model loads on one
    GPU). A lock around construction must make only one thread actually build,
    with the rest blocking and reusing its result."""
    import time

    monkeypatch.setattr(query_mod, "_default_retriever_singleton", None)
    build_calls = []

    def fake_maybe_rerank(base, config, embed_service_config=None):
        time.sleep(0.1)  # widen the race window so an unlocked bug reliably shows up
        build_calls.append(base)
        return base

    monkeypatch.setattr(query_mod, "_maybe_rerank", fake_maybe_rerank)
    monkeypatch.setattr("src.index.embedder.BGEM3Embedder", lambda: "embedder", raising=False)
    monkeypatch.setattr("src.index.QdrantStore", lambda config: "store", raising=False)
    monkeypatch.setattr(
        "src.index.IndexConfig.from_env_file", classmethod(lambda cls: "config"), raising=False,
    )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [f.result() for f in [pool.submit(query_mod._default_retriever) for _ in range(4)]]

    assert len(build_calls) == 1
    assert all(r is results[0] for r in results)


def test_answer_uses_default_llm_client_when_llm_not_provided(monkeypatch):
    retr = FakeRetriever([_src(1)])
    fake_llm = FakeLLM('{"answer": "x", "used_source_ids": [1]}')
    calls = []

    def fake_llm_client_from_config(cfg):
        calls.append(cfg)
        return fake_llm

    monkeypatch.setattr(query_mod, "llm_client_from_config", fake_llm_client_from_config)
    config = QueryConfig(api_key="k", model="m", base_url="u", top_k=1)

    a = answer("q", retriever=retr, config=config)

    assert calls == [config]
    assert fake_llm.called is True
    assert a.text == "x"


def test_answer_uses_context_builder_when_provided():
    retr = FakeRetriever([_src(1), _src(2)])
    llm = FakeLLM('{"answer": "итог", "used_source_ids": [1]}')

    class FakeContextBuilder:
        def __init__(self):
            self.received = None

        def build(self, sources):
            self.received = sources
            return sources[:1]  # keep only the first

    ctx = FakeContextBuilder()
    a = answer("вопрос?", retriever=retr, llm=llm, config=QueryConfig(top_k=2),
               context_builder=ctx)
    assert ctx.received == [_src(1), _src(2)]
    assert a.retrieved == [_src(1), _src(2)]  # full list still kept for debug/UI
    assert [s.n for s in a.sources] == [1]
    assert a.context == [_src(1)]  # what the context_builder actually returned


def test_answer_fires_on_event_for_each_stage():
    retr = FakeRetriever([_src(1), _src(2)])
    llm = FakeLLM('{"answer": "итог", "used_source_ids": [1]}')
    events = []
    a = answer("вопрос?", retriever=retr, llm=llm, config=QueryConfig(top_k=2),
               on_event=lambda name, data: events.append((name, data)))

    names = [n for n, _ in events]
    assert names == ["retrieval", "context", "answer"]
    assert events[0][1] == {"n_results": 2, "sources": [
        {"book_id": "b", "page_start": 1, "page_end": 1, "score": 1.0},
        {"book_id": "b", "page_start": 2, "page_end": 2, "score": 1.0},
    ]}
    assert events[1][1] == {"n_before": 2, "n_after": 2}
    assert events[2][1]["text"] == a.text
    assert events[2][1]["sources"][0]["n"] == 1


def test_answer_fires_retrieval_and_answer_events_on_empty_result():
    retr = FakeRetriever([])
    llm = FakeLLM("unused")
    events = []
    answer("вопрос?", retriever=retr, llm=llm, config=QueryConfig(),
           on_event=lambda name, data: events.append((name, data)))

    names = [n for n, _ in events]
    assert names == ["retrieval", "answer"]
    assert events[0][1] == {"n_results": 0, "sources": []}
    assert "не найдено" in events[1][1]["text"].lower()


def test_answer_without_on_event_behaves_exactly_as_before():
    retr = FakeRetriever([_src(1)])
    llm = FakeLLM('{"answer": "x", "used_source_ids": [1]}')
    a = answer("q", retriever=retr, llm=llm, config=QueryConfig(top_k=1))
    assert a.text == "x"


def test_answer_still_works_with_traced_helpers_and_context_builder(monkeypatch):
    """Regression guard for the @traced refactor: with tracing disabled (the
    test-suite default), _traced_search/_traced_context_build/_traced_llm_call
    must behave exactly like inline calls -- this repeats
    test_answer_uses_context_builder_when_provided end-to-end through the
    now-decorated call chain."""
    retr = FakeRetriever([_src(1), _src(2)])
    llm = FakeLLM('{"answer": "итог", "used_source_ids": [1]}')

    class FakeContextBuilder:
        def build(self, sources):
            return sources[:1]

    a = answer("вопрос?", retriever=retr, llm=llm, config=QueryConfig(top_k=2),
               context_builder=FakeContextBuilder())

    assert a.text == "итог"
    assert [s.n for s in a.sources] == [1]
    assert a.context == [_src(1)]


from src.embed_service.config import EmbedServiceConfig


def test_maybe_rerank_uses_network_reranker_when_embed_service_enabled(monkeypatch):
    from src.query.config import RerankConfig
    from src.query.rerank import NetworkReranker

    class FakeBaseRetriever:
        def search(self, question, *, top_k, book_id=None):
            return []

    wrapped = query_mod._maybe_rerank(
        FakeBaseRetriever(),
        RerankConfig(enabled=True, device="cpu"),
        EmbedServiceConfig(enabled=True, host="h", port=1234),
    )
    assert isinstance(wrapped._reranker, NetworkReranker)
    assert wrapped._reranker._host == "h"


def test_maybe_rerank_defaults_to_local_when_no_embed_service_config_given():
    from src.query.config import RerankConfig
    from src.query.rerank import BGEReranker

    class FakeBaseRetriever:
        def search(self, question, *, top_k, book_id=None):
            return []

    wrapped = query_mod._maybe_rerank(FakeBaseRetriever(), RerankConfig(enabled=True, device="cpu"))
    assert isinstance(wrapped._reranker, BGEReranker)


def test_default_retriever_uses_network_embedder_when_embed_service_enabled(monkeypatch):
    from src.index.embedder import NetworkEmbedder

    monkeypatch.setattr(query_mod, "_default_retriever_singleton", None)

    built_with = []

    def fake_maybe_rerank(base, rerank_config, embed_service_config=None):
        built_with.append(embed_service_config)
        return base

    monkeypatch.setattr(query_mod, "_maybe_rerank", fake_maybe_rerank)
    monkeypatch.setattr(
        "src.embed_service.config.EmbedServiceConfig.from_env_file",
        classmethod(lambda cls: EmbedServiceConfig(enabled=True, host="h", port=1234)),
    )
    monkeypatch.setattr("src.index.QdrantStore", lambda config: "store", raising=False)
    monkeypatch.setattr(
        "src.index.IndexConfig.from_env_file", classmethod(lambda cls: "config"), raising=False,
    )

    retriever = query_mod._default_retriever()

    assert isinstance(retriever._embedder, NetworkEmbedder)
    assert retriever._embedder._host == "h"
    assert built_with[0] == EmbedServiceConfig(enabled=True, host="h", port=1234)
