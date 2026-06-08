# src/eval/metrics.py
from __future__ import annotations


def source_pages(page_start: int, page_end: int) -> set[int]:
    """Inclusive page span a Source covers."""
    return set(range(page_start, page_end + 1))


def is_relevant(pages: set[int], gold: set[int]) -> bool:
    return bool(pages & gold)


def first_relevant_rank(ranked_pages: list[set[int]], gold: set[int]) -> int | None:
    """1-based rank of the first relevant entry, or None."""
    for rank, pages in enumerate(ranked_pages, start=1):
        if is_relevant(pages, gold):
            return rank
    return None


def hit_at_k(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def reciprocal_rank(rank: int | None) -> float:
    return 1.0 / rank if rank is not None else 0.0


def recall_at_k(ranked_pages: list[set[int]], gold: set[int], k: int) -> float:
    if not gold:
        return 0.0
    covered: set[int] = set()
    for pages in ranked_pages[:k]:
        covered |= pages
    return len(gold & covered) / len(gold)
