# tests/test_eval_runner.py
from src.eval.runner import evaluate, format_report
from src.eval.schema import GoldItem
from src.query.schema import Source


class FakeRetriever:
    """Returns canned Sources keyed by the question text."""

    def __init__(self, by_question):
        self._by_question = by_question

    def search(self, question, *, top_k, book_id=None):
        return self._by_question[question][:top_k]


def _src(n, page_start, page_end, book_id="b"):
    return Source(n=n, book_id=book_id, chunk_index=n, page_start=page_start,
                  page_end=page_end, heading_path=[], text=f"t{n}", score=1.0)


def _gold(id, q, pages):
    return GoldItem(id=id, question=q, book_id="b", pages=pages)


def test_evaluate_computes_hit_mrr_recall():
    retr = FakeRetriever({
        "q1": [_src(1, 1, 1), _src(2, 169, 169)],  # relevant page 169 at rank 2
        "q2": [_src(1, 5, 5)],                       # no relevant page
    })
    gold = [_gold("q1", "q1", [169]), _gold("q2", "q2", [99])]
    rep = evaluate(retr, gold, ks=(1, 3))
    assert rep.hit_at_k[1] == 0.0      # q1 rel at rank 2, q2 miss
    assert rep.hit_at_k[3] == 0.5      # q1 hit, q2 miss
    assert rep.mrr == 0.25             # (1/2 + 0) / 2
    assert rep.recall_at_k[3] == 0.5   # q1 recall 1.0, q2 0.0


class RecordingRetriever:
    def __init__(self, sources):
        self._sources = sources
        self.seen_book_id = "unset"

    def search(self, question, *, top_k, book_id=None):
        self.seen_book_id = book_id
        return self._sources[:top_k]


def test_evaluate_default_filters_by_book_id():
    r = RecordingRetriever([_src(1, 1, 1)])
    evaluate(r, [_gold("q1", "q1", [1])], ks=(1,))
    assert r.seen_book_id == "b"


def test_evaluate_filter_book_false_passes_no_book_id():
    r = RecordingRetriever([_src(1, 1, 1)])
    evaluate(r, [_gold("q1", "q1", [1])], ks=(1,), filter_book=False)
    assert r.seen_book_id is None


def test_evaluate_masks_wrong_book_source():
    # gold book is "b"; a source from "other" on the gold page must NOT count
    retr = FakeRetriever({"q1": [_src(1, 169, 169, book_id="other")]})
    rep = evaluate(retr, [_gold("q1", "q1", [169])], ks=(1,), filter_book=False)
    assert rep.hit_at_k[1] == 0.0
    assert rep.per_question[0].first_relevant_rank is None


def test_evaluate_same_book_source_counts():
    retr = FakeRetriever({"q1": [_src(1, 169, 169, book_id="b")]})
    rep = evaluate(retr, [_gold("q1", "q1", [169])], ks=(1,), filter_book=False)
    assert rep.hit_at_k[1] == 1.0


def test_format_report_lists_worst_misses():
    retr = FakeRetriever({"missing question": [_src(1, 5, 5)]})
    gold = [_gold("q1", "missing question", [99])]
    rep = evaluate(retr, gold, ks=(1,))
    out = format_report(rep)
    assert "MISS" in out
    assert "missing question" in out
    assert "MRR: 0.000" in out
