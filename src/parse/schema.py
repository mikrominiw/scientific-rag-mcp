from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass
class Block:
    type: str
    content: str
    order: int | None
    bbox: tuple[float, float, float, float]


@dataclass
class Page:
    book_id: str
    page_number: int
    markdown: str
    blocks: list[Block]
    engine: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Page":
        blocks = [
            Block(
                type=b["type"],
                content=b["content"],
                order=b["order"],
                bbox=tuple(b["bbox"]),
            )
            for b in d["blocks"]
        ]
        return cls(
            book_id=d["book_id"],
            page_number=d["page_number"],
            markdown=d["markdown"],
            blocks=blocks,
            engine=d["engine"],
        )
