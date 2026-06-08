# tests/test_eval_metrics.py
from src.eval.metrics import (
    first_relevant_rank,
    hit_at_k,
    is_relevant,
    recall_at_k,
    reciprocal_rank,
    source_pages,
)


def test_source_pages_inclusive_range():
    assert source_pages(5, 7) == {5, 6, 7}
    assert source_pages(5, 5) == {5}


def test_is_relevant_on_overlap():
    assert is_relevant({5, 6}, {6, 7}) is True
    assert is_relevant({5, 6}, {7, 8}) is False


def test_first_relevant_rank_finds_earliest():
    assert first_relevant_rank([{1}, {2}, {9}, {3}], {9}) == 3


def test_first_relevant_rank_none_when_absent():
    assert first_relevant_rank([{1}, {2}], {9}) is None


def test_hit_at_k():
    assert hit_at_k(3, 5) is True
    assert hit_at_k(6, 5) is False
    assert hit_at_k(None, 5) is False


def test_reciprocal_rank():
    assert reciprocal_rank(1) == 1.0
    assert reciprocal_rank(4) == 0.25
    assert reciprocal_rank(None) == 0.0


def test_recall_at_k_partial_then_full():
    ranked = [{169}, {170}, {500}]
    assert recall_at_k(ranked, {169, 170}, 1) == 0.5
    assert recall_at_k(ranked, {169, 170}, 2) == 1.0


def test_recall_at_k_empty_gold_is_zero():
    assert recall_at_k([{1}], set(), 5) == 0.0
