from src.query.context import TokenBudgetContextBuilder
from src.query.schema import Source


def _src(n, book_id, chunk_index, text, score, page=1):
    return Source(n=n, book_id=book_id, chunk_index=chunk_index, page_start=page,
                  page_end=page, heading_path=[], text=text, score=score)


def _count_words(text: str) -> int:
    return len(text.split())


def test_merges_two_adjacent_chunks_same_book():
    sources = [
        _src(1, "b", 1, "one two", 0.5),
        _src(2, "b", 2, "three four", 0.9),
    ]
    builder = TokenBudgetContextBuilder(_count_words, budget=100)
    out = builder.build(sources)
    assert len(out) == 1
    assert out[0].text == "one two\n\nthree four"


def test_merges_three_adjacent_chunks_transitively():
    sources = [
        _src(1, "b", 1, "a", 0.1),
        _src(2, "b", 2, "b", 0.2),
        _src(3, "b", 3, "c", 0.3),
    ]
    builder = TokenBudgetContextBuilder(_count_words, budget=100)
    out = builder.build(sources)
    assert len(out) == 1
    assert out[0].text == "a\n\nb\n\nc"


def test_does_not_merge_different_books():
    sources = [
        _src(1, "b1", 1, "a", 0.5),
        _src(2, "b2", 1, "b", 0.5),
    ]
    builder = TokenBudgetContextBuilder(_count_words, budget=100)
    out = builder.build(sources)
    assert len(out) == 2


def test_does_not_merge_non_adjacent_chunk_index():
    sources = [
        _src(1, "b", 1, "a", 0.5),
        _src(2, "b", 5, "b", 0.5),
    ]
    builder = TokenBudgetContextBuilder(_count_words, budget=100)
    out = builder.build(sources)
    assert len(out) == 2


def test_dedups_exact_duplicate_chunk():
    sources = [
        _src(1, "b", 1, "a", 0.5),
        _src(2, "b", 1, "a", 0.5),
    ]
    builder = TokenBudgetContextBuilder(_count_words, budget=100)
    out = builder.build(sources)
    assert len(out) == 1


def test_merged_group_takes_max_score_and_page_range():
    sources = [
        _src(1, "b", 1, "a", 0.2, page=3),
        _src(2, "b", 2, "b", 0.9, page=4),
    ]
    builder = TokenBudgetContextBuilder(_count_words, budget=100)
    out = builder.build(sources)
    assert out[0].score == 0.9
    assert out[0].page_start == 3
    assert out[0].page_end == 4


def test_exact_duplicate_dedup_takes_max_score():
    sources = [
        _src(1, "b", 1, "a", 0.2),
        _src(2, "b", 1, "a", 0.9),
    ]
    builder = TokenBudgetContextBuilder(_count_words, budget=100)
    out = builder.build(sources)
    assert len(out) == 1
    assert out[0].score == 0.9


def test_build_empty_list_returns_empty():
    builder = TokenBudgetContextBuilder(_count_words, budget=100)
    out = builder.build([])
    assert out == []


def test_build_single_source_passthrough():
    sources = [_src(1, "b", 1, "a", 0.5)]
    builder = TokenBudgetContextBuilder(_count_words, budget=100)
    out = builder.build(sources)
    assert len(out) == 1
    assert out[0].text == "a"
    assert out[0].score == 0.5


def test_sorts_by_score_descending_when_no_merge_possible():
    # score-desc order is [high, mid, low]; since Task 4 added U-shape reorder
    # as the final pipeline step, the highest-scored source still lands first
    # but the rest are interleaved front/back rather than left in plain order.
    sources = [
        _src(1, "b1", 1, "low", 0.1),
        _src(2, "b2", 1, "high", 0.9),
        _src(3, "b3", 1, "mid", 0.5),
    ]
    builder = TokenBudgetContextBuilder(_count_words, budget=100)
    out = builder.build(sources)
    assert [s.text for s in out] == ["high", "low", "mid"]


def test_budget_cutoff_drops_tail_sources():
    # each source is 3 words; budget=7 -> fits first (3) + second (3) = 6, third would push to 9
    sources = [
        _src(1, "b1", 1, "a a a", 0.9),
        _src(2, "b2", 1, "b b b", 0.5),
        _src(3, "b3", 1, "c c c", 0.1),
    ]
    builder = TokenBudgetContextBuilder(_count_words, budget=7)
    out = builder.build(sources)
    assert [s.text for s in out] == ["a a a", "b b b"]


def test_budget_cutoff_keeps_first_source_even_if_over_budget():
    sources = [
        _src(1, "b1", 1, "a a a a a a a a a a", 0.9),  # 10 words, budget is 3
        _src(2, "b2", 1, "b b b", 0.5),
    ]
    builder = TokenBudgetContextBuilder(_count_words, budget=3)
    out = builder.build(sources)
    assert [s.text for s in out] == ["a a a a a a a a a a"]


def test_merged_group_score_ranks_by_max_after_merge():
    # Two adjacent low/high-scored chunks merge into one group taking
    # max(0.3, 0.8) = 0.8, which should then rank above the unmerged
    # single source scored 0.6.
    sources = [
        _src(1, "b1", 1, "low", 0.3),
        _src(2, "b1", 2, "high", 0.8),
        _src(3, "b2", 1, "mid", 0.6),
    ]
    builder = TokenBudgetContextBuilder(_count_words, budget=100)
    out = builder.build(sources)
    assert [s.text for s in out] == ["low\n\nhigh", "mid"]
    assert out[0].score == 0.8


def test_u_shape_reorder_places_best_at_edges():
    # scores desc: high(0.9), mid2(0.7), mid1(0.5), low(0.1) -> after sort+cutoff order is
    # [high, mid2, mid1, low]; U-shape: high->pos0, mid2->pos3(last), mid1->pos1, low->pos2
    sources = [
        _src(1, "b1", 1, "low", 0.1),
        _src(2, "b2", 1, "mid1", 0.5),
        _src(3, "b3", 1, "mid2", 0.7),
        _src(4, "b4", 1, "high", 0.9),
    ]
    builder = TokenBudgetContextBuilder(_count_words, budget=100)
    out = builder.build(sources)
    assert [s.text for s in out] == ["high", "mid1", "low", "mid2"]


def test_renumbers_sources_1_based_in_final_order():
    sources = [
        _src(1, "b1", 1, "low", 0.1),
        _src(2, "b2", 1, "high", 0.9),
    ]
    builder = TokenBudgetContextBuilder(_count_words, budget=100)
    out = builder.build(sources)
    assert [s.n for s in out] == [1, 2]
    assert out[0].text == "high"


from src.query import _maybe_build_context
from src.query.config import ContextConfig


class FakeContextBuilder:
    def __init__(self, out):
        self._out = out
        self.received = None

    def build(self, sources):
        self.received = sources
        return self._out


def test_maybe_build_context_disabled_returns_input_unchanged():
    sources = [_src(1, "b", 1, "a", 0.5)]
    out = _maybe_build_context(sources, ContextConfig(enabled=False))
    assert out is sources


def test_maybe_build_context_enabled_uses_default_builder(monkeypatch):
    sources = [_src(1, "b", 1, "a", 0.5)]
    fake = FakeContextBuilder([sources[0]])
    monkeypatch.setattr(
        "src.query.TokenBudgetContextBuilder", lambda **kwargs: fake, raising=False,
    )
    out = _maybe_build_context(sources, ContextConfig(enabled=True, token_budget=123))
    assert out == [sources[0]]
    assert fake.received == sources
