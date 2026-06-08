from __future__ import annotations

import json
import re
from pathlib import Path

from .schema import Page

DEFAULT_ROOT = Path("data/parsed")


def book_id_from_path(pdf: Path) -> str:
    stem = Path(pdf).stem.lower()
    stem = re.sub(r"[^a-z0-9]+", "_", stem)
    return stem.strip("_")


class Cache:
    def __init__(self, root: Path = DEFAULT_ROOT):
        self.root = Path(root)

    def _dir(self, book_id: str) -> Path:
        return self.root / book_id

    def _md(self, book_id: str, page_no: int) -> Path:
        return self._dir(book_id) / f"page_{page_no:04d}.md"

    def _json(self, book_id: str, page_no: int) -> Path:
        return self._dir(book_id) / f"page_{page_no:04d}.json"

    def imgs_dir(self, book_id: str) -> Path:
        return self._dir(book_id) / "imgs"

    def exists(self, book_id: str, page_no: int) -> bool:
        return self._md(book_id, page_no).exists() and self._json(book_id, page_no).exists()

    def save(self, page: Page) -> None:
        self._dir(page.book_id).mkdir(parents=True, exist_ok=True)
        self._md(page.book_id, page.page_number).write_text(page.markdown, encoding="utf-8")
        self._json(page.book_id, page.page_number).write_text(
            json.dumps(page.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load(self, book_id: str, page_no: int) -> Page:
        d = json.loads(self._json(book_id, page_no).read_text(encoding="utf-8"))
        return Page.from_dict(d)
