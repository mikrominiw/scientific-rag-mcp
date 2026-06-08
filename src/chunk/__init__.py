from __future__ import annotations

from typing import TYPE_CHECKING

from .cache import ChunkCache
from .chunker import flatten_pages, split_oversized, _pack
from .schema import Chunk
from .tokenizer import default_token_counter

if TYPE_CHECKING:
    from src.parse.schema import Page

__all__ = ["Chunk", "ChunkCache", "chunk_pages", "load_chunks"]


def chunk_pages(
    pages,
    *,
    book_id: str | None = None,
    target_tokens: int = 512,
    max_tokens: int = 1024,
    overlap_tokens: int = 75,
    token_counter=None,                  # callable(str) -> int; defaults to BGE-M3
    cache: ChunkCache | None = None,
) -> list[Chunk]:
    """Turn a parser's ``list[Page]`` into retrieval ``Chunk``s.

    Structure-aware recursive packing over blocks (see the design spec). Token
    sizes are measured with ``token_counter`` (defaults to the BGE-M3 tokenizer).
    If a ``cache`` is given, existing chunk files are NOT overwritten. Because all
    chunk boundaries are recomputed together in one pass, any change to the input
    pages or the size parameters requires clearing the cache first to take effect.
    """
    pages = list(pages)
    if not pages:
        return []
    counter = token_counter or default_token_counter()
    book_id = book_id or pages[0].book_id

    units = flatten_pages(pages)
    units = split_oversized(units, target_tokens, max_tokens, counter)
    chunks = _pack(units, book_id, target=target_tokens, max_tokens=max_tokens,
                   overlap=overlap_tokens, counter=counter)

    if cache is not None:
        for c in chunks:
            if not cache.exists(book_id, c.chunk_index):
                cache.save(c)
    return chunks


def load_chunks(book_id: str, *, cache: ChunkCache | None = None) -> list[Chunk]:
    """Load previously cached chunks for a book (empty if none)."""
    return (cache or ChunkCache()).load_all(book_id)
