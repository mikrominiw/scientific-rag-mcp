from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Chunk:
    book_id: str
    chunk_index: int
    text: str
    token_count: int
    page_start: int
    page_end: int
    order_start: int | None
    order_end: int | None
    heading_path: list[str] = field(default_factory=list)
    block_types: list[str] = field(default_factory=list)
    image_refs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)
