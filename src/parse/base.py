from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

import pymupdf

from .cache import Cache
from .schema import Page

log = logging.getLogger(__name__)


class Parser(ABC):
    def __init__(self, cache: Cache | None = None):
        self.cache = cache or Cache()

    def _page_numbers(self, pdf: Path) -> list[int]:
        with pymupdf.open(pdf) as doc:
            return list(range(1, doc.page_count + 1))

    def parse(self, pdf: Path, book_id: str,
              on_progress: Callable[[int, int], None] | None = None) -> list[Page]:
        pdf = Path(pdf)  # accept str for convenience
        all_pages = self._page_numbers(pdf)
        total = len(all_pages)
        cached = {p: self.cache.load(book_id, p) for p in all_pages if self.cache.exists(book_id, p)}
        missing = [p for p in all_pages if p not in cached]
        if on_progress:
            on_progress(len(cached), total)  # cache hits count as instant progress

        def _report(done_missing: int, _total_missing: int) -> None:
            if on_progress:
                on_progress(len(cached) + done_missing, total)

        fresh = self._extract_pages(pdf, book_id, missing, on_progress=_report) if missing else []

        by_no = dict(cached)
        for page in fresh:  # save and index in one pass
            self.cache.save(page)
            by_no[page.page_number] = page

        skipped = [p for p in missing if p not in by_no]
        if skipped:
            log.warning("Pages not parsed for %s: %s", book_id, skipped)
        return [by_no[p] for p in all_pages if p in by_no]

    @abstractmethod
    def _extract_pages(self, pdf: Path, book_id: str, page_numbers: list[int],
                        on_progress: Callable[[int, int], None] | None = None) -> list[Page]:
        ...
