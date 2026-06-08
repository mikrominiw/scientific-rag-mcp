from __future__ import annotations

import json
from pathlib import Path

from .schema import Chunk

DEFAULT_ROOT = Path("data/chunks")


class ChunkCache:
    def __init__(self, root: Path = DEFAULT_ROOT):
        self.root = Path(root)

    def _dir(self, book_id: str) -> Path:
        return self.root / book_id

    def _json(self, book_id: str, idx: int) -> Path:
        return self._dir(book_id) / f"chunk_{idx:04d}.json"

    def _md(self, book_id: str, idx: int) -> Path:
        return self._dir(book_id) / f"chunk_{idx:04d}.md"

    def exists(self, book_id: str, idx: int) -> bool:
        return self._json(book_id, idx).exists() and self._md(book_id, idx).exists()

    def save(self, chunk: Chunk) -> None:
        self._dir(chunk.book_id).mkdir(parents=True, exist_ok=True)
        self._md(chunk.book_id, chunk.chunk_index).write_text(chunk.text, encoding="utf-8")
        self._json(chunk.book_id, chunk.chunk_index).write_text(
            json.dumps(chunk.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load(self, book_id: str, idx: int) -> Chunk:
        d = json.loads(self._json(book_id, idx).read_text(encoding="utf-8"))
        return Chunk.from_dict(d)

    def load_all(self, book_id: str) -> list[Chunk]:
        d = self._dir(book_id)
        if not d.exists():
            return []
        idxs = sorted(int(p.stem.split("_")[1]) for p in d.glob("chunk_*.json"))
        return [self.load(book_id, i) for i in idxs]
