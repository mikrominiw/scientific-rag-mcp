from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace

from src.chunk.tokenizer import BGEM3TokenCounter, TokenCounter

from .schema import Source


class ContextBuilder(ABC):
    @abstractmethod
    def build(self, sources: list[Source]) -> list[Source]: ...


def _dedup_and_merge_adjacent(sources: list[Source]) -> list[Source]:
    """Drop exact (book_id, chunk_index) duplicates, then merge chunks that are
    adjacent (chunk_index differs by 1) within the same book into one Source.

    Exact duplicates (e.g. the same chunk surfaced via both the dense and
    sparse retrieval channels with different scores) are reconciled rather
    than blind-skipped: the kept entry takes max(score) and the min/max page
    range across all duplicates, so the "best" score always wins."""
    seen: dict[tuple[str, int], Source] = {}
    for s in sources:
        key = (s.book_id, s.chunk_index)
        existing = seen.get(key)
        if existing is None:
            seen[key] = s
        else:
            seen[key] = replace(
                existing,
                score=max(existing.score, s.score),
                page_start=min(existing.page_start, s.page_start),
                page_end=max(existing.page_end, s.page_end),
            )

    ordered = sorted(seen.values(), key=lambda s: (s.book_id, s.chunk_index))

    groups: list[dict] = []
    for s in ordered:
        if groups:
            g = groups[-1]
            if g["book_id"] == s.book_id and g["last_index"] == s.chunk_index - 1:
                g["texts"].append(s.text)
                g["page_start"] = min(g["page_start"], s.page_start)
                g["page_end"] = max(g["page_end"], s.page_end)
                g["score"] = max(g["score"], s.score)
                g["last_index"] = s.chunk_index
                continue
        groups.append({
            "book_id": s.book_id,
            "chunk_index": s.chunk_index,
            "last_index": s.chunk_index,
            "heading_path": s.heading_path,
            "page_start": s.page_start,
            "page_end": s.page_end,
            "score": s.score,
            "texts": [s.text],
        })

    return [
        Source(
            n=0,
            book_id=g["book_id"],
            chunk_index=g["chunk_index"],
            page_start=g["page_start"],
            page_end=g["page_end"],
            heading_path=g["heading_path"],
            text="\n\n".join(g["texts"]),
            score=g["score"],
        )
        for g in groups
    ]


def _sort_by_score_desc(sources: list[Source]) -> list[Source]:
    return sorted(sources, key=lambda s: s.score, reverse=True)


def _cut_to_budget(sources: list[Source], token_counter: TokenCounter, budget: int) -> list[Source]:
    kept: list[Source] = []
    total = 0
    for s in sources:
        t = token_counter(s.text)
        # always keep the first source, even if it alone exceeds budget
        if kept and total + t > budget:
            break
        total += t
        kept.append(s)
    return kept


def _u_shape_reorder(sources: list[Source]) -> list[Source]:
    """Interleave a score-sorted list front/back: best first, second-best last,
    third-best second, etc. -- against lost-in-the-middle, keeps the most
    relevant sources at the edges of the final context."""
    n = len(sources)
    result: list[Source | None] = [None] * n
    left, right = 0, n - 1
    for i, s in enumerate(sources):
        if i % 2 == 0:
            result[left] = s
            left += 1
        else:
            result[right] = s
            right -= 1
    return result


def _renumber(sources: list[Source]) -> list[Source]:
    return [replace(s, n=i) for i, s in enumerate(sources, start=1)]


class TokenBudgetContextBuilder(ContextBuilder):
    """Merges adjacent chunks, priority-sorts by score, cuts off at a token
    budget (dropping whole sources rather than truncating text), reorders
    the survivors U-shape (best-first-and-last) to counter lost-in-the-middle,
    and renumbers `Source.n` 1..N in final display order so citation labels
    stay consistent with what is actually shown."""

    def __init__(self, token_counter: TokenCounter | None = None, budget: int = 4000) -> None:
        self._token_counter = token_counter or BGEM3TokenCounter()
        self._budget = budget

    def build(self, sources: list[Source]) -> list[Source]:
        merged = _dedup_and_merge_adjacent(sources)
        prioritized = _sort_by_score_desc(merged)
        kept = _cut_to_budget(prioritized, self._token_counter, self._budget)
        reordered = _u_shape_reorder(kept)
        return _renumber(reordered)
