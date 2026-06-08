# tests/test_query_answer.py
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
