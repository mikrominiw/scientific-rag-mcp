# src/query/schema.py
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Source:
    """One retrieved chunk surfaced as a citation candidate.
    ``n`` is the 1-based number the LLM sees and cites."""

    n: int
    book_id: str
    chunk_index: int
    page_start: int
    page_end: int
    heading_path: list[str]
    text: str
    score: float


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Source] = field(default_factory=list)    # only the cited ones
    retrieved: list[Source] = field(default_factory=list)  # full top-k (debug/UI)
