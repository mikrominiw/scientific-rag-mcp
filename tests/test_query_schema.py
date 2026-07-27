# tests/test_query_schema.py
from src.query.schema import Answer, Source


def test_source_fields():
    s = Source(n=1, book_id="b", chunk_index=3, page_start=10, page_end=11,
               heading_path=["Ch", "Sec"], text="body", score=0.5)
    assert s.n == 1
    assert s.page_end == 11
    assert s.heading_path == ["Ch", "Sec"]


def test_answer_defaults():
    a = Answer(question="q?", text="ans")
    assert a.question == "q?"
    assert a.text == "ans"
    assert a.sources == []
    assert a.retrieved == []
    assert a.context == []
