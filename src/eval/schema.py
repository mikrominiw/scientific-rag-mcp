# src/eval/schema.py
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GoldItem:
    """One labelled question: the gold answer lives on these book pages."""

    id: str
    question: str
    book_id: str
    pages: list[int]
    note: str | None = None
    cell: str | None = None   # cross-lingual cell tag, e.g. "RU->EN"; set by loader


@dataclass(frozen=True)
class QuestionResult:
    """Per-question outcome of a retrieval run."""

    item: GoldItem
    first_relevant_rank: int | None  # 1-based rank of first relevant Source; None if none
    hits: dict[int, bool]            # k -> a relevant Source was in top-k
    recall: dict[int, float]         # k -> fraction of gold pages covered by top-k


@dataclass(frozen=True)
class EvalReport:
    """Aggregate over all questions + per-question detail."""

    ks: tuple[int, ...]
    hit_at_k: dict[int, float]
    mrr: float
    recall_at_k: dict[int, float]
    per_question: list[QuestionResult]
