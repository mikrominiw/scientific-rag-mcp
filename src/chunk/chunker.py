from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .classify import is_atomic, is_heading, is_image, is_noise, extract_image_paths
from .schema import Chunk

if TYPE_CHECKING:  # avoid importing the heavy parser package at runtime
    from src.parse.schema import Page


@dataclass
class _Unit:
    kind: str                     # "text" | "image"
    text: str
    page: int
    order: int | None
    type: str
    atomic: bool = False
    image_refs: list[str] = field(default_factory=list)
    heading: bool = False


def _ordered_blocks(blocks):
    # Reading order; blocks without an order (e.g. some figures) sort to the end, stable.
    return sorted(blocks, key=lambda b: (b.order is None, b.order if b.order is not None else 0))


def flatten_pages(pages) -> list[_Unit]:
    """Concatenate all pages into one reading-order unit stream.

    Drops noise (page furniture). Image blocks become text-less image units
    carrying their imgs/ paths. Each unit remembers its source page number.
    """
    units: list[_Unit] = []
    for page in pages:
        pno = page.page_number
        for block in _ordered_blocks(page.blocks):
            if is_noise(block):
                continue
            if is_image(block):
                units.append(_Unit(
                    kind="image", text="", page=pno, order=block.order,
                    type=block.type, image_refs=extract_image_paths(block.content),
                ))
                continue
            content = (block.content or "").strip()
            if not content:
                continue
            units.append(_Unit(
                kind="text", text=content, page=pno, order=block.order,
                type=block.type, atomic=is_atomic(block), heading=is_heading(block),
            ))
    return units


_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    return [p for p in _SENT_RE.split(text.strip()) if p]


def _split_words(text: str, target: int, counter) -> list[str]:
    """Word-level fallback: split a punctuation-free run into pieces of <= target tokens.

    Bounds each piece to ``target`` tokens, except a single whitespace-delimited word
    that itself exceeds ``target`` (rare with subword tokenizers) stays whole.
    """
    words = text.split()
    pieces: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for w in words:
        wt = counter(w)
        if cur and cur_tok + wt > target:
            pieces.append(" ".join(cur))
            cur, cur_tok = [], 0
        cur.append(w)
        cur_tok += wt
    if cur:
        pieces.append(" ".join(cur))
    return pieces or [text]


def _pack_sentences(text: str, target: int, counter) -> list[str]:
    """Greedily bin sentences into ~<= target-token pieces; oversized sentences are word-split."""
    pieces: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for sent in split_sentences(text):
        st = counter(sent)
        if st > target:
            # Sentence itself is oversized — flush current buffer then word-split it.
            if cur:
                pieces.append(" ".join(cur))
                cur, cur_tok = [], 0
            pieces.extend(_split_words(sent, target, counter))
            continue
        if cur and cur_tok + st > target:
            pieces.append(" ".join(cur))
            cur, cur_tok = [], 0
        cur.append(sent)
        cur_tok += st
    if cur:
        pieces.append(" ".join(cur))
    return pieces or [text]


def split_oversized(units: list[_Unit], target: int, max_tokens: int, counter) -> list[_Unit]:
    """Pre-pass: split any non-atomic text unit larger than the ceiling into
    sentence-packed pieces (each ~<= target). Atomic and image units pass through."""
    out: list[_Unit] = []
    for u in units:
        if u.kind != "text" or u.atomic or counter(u.text) <= max_tokens:
            out.append(u)
            continue
        for piece in _pack_sentences(u.text, target, counter):
            out.append(_Unit(
                kind="text", text=piece, page=u.page, order=u.order,
                type=u.type, atomic=False, heading=u.heading,
            ))
    return out


# ---------------------------------------------------------------------------
# Core packer
# ---------------------------------------------------------------------------


def _new_state(heading_path: list[str]) -> dict:
    return {
        "texts": [], "tok": 0, "pages": [], "orders": [],
        "types": [], "images": [], "heading": list(heading_path), "last_atomic": False,
    }


def _add(state: dict, u, cost: int) -> None:
    state["texts"].append(u.text)
    state["tok"] += cost
    state["pages"].append(u.page)
    if u.order is not None:
        state["orders"].append(u.order)
    state["types"].append(u.type)
    state["last_atomic"] = u.atomic


def _emit(state: dict, book_id: str, idx: int, counter) -> Chunk | None:
    text = "\n\n".join(state["texts"]).strip()
    if not text:  # image-only state: refs ride with a neighboring text chunk, not alone
        return None
    orders = [o for o in state["orders"] if o is not None]
    return Chunk(
        book_id=book_id,
        chunk_index=idx,
        text=text,
        token_count=counter(text) if text else 0,
        page_start=min(state["pages"]) if state["pages"] else 0,
        page_end=max(state["pages"]) if state["pages"] else 0,
        order_start=min(orders) if orders else None,
        order_end=max(orders) if orders else None,
        heading_path=list(state["heading"]),
        block_types=list(dict.fromkeys(state["types"])),  # dedup, keep order
        image_refs=list(state["images"]),
    )


def _tail_overlap(text: str, overlap: int, counter) -> str:
    """Return the shortest tail of ``text`` (in whole sentences) that fills
    up to but not exceeding ``overlap`` tokens.  Uses ``>=`` so a single
    sentence that exactly hits the budget stops further accumulation."""
    out: list[str] = []
    tok = 0
    for sent in reversed(split_sentences(text)):
        st = counter(sent)
        if out and tok + st >= overlap:
            break
        out.insert(0, sent)
        tok += st
    return " ".join(out)


def _pack(units, book_id: str, *, target: int, max_tokens: int, overlap: int, counter) -> list[Chunk]:
    """Greedy packer: accumulate _Unit objects into ~target-token Chunks.

    Invariants:
    - Close the current chunk *before* adding a unit that would exceed target.
    - Atomic blocks are never split; a lone oversized atomic block becomes its
      own (oversized) chunk.
    - Overlap carries tail sentences into the next chunk, but NOT across an
      atomic boundary.
    - Image units attach refs + page without contributing text.
    - heading_path snapshot is taken at the moment a new state is opened, so
      chunks following a heading carry it correctly.
    """
    chunks: list[Chunk] = []
    heading_path: list[str] = []
    state = _new_state(heading_path)
    idx = 0

    def flush_and_reset():
        nonlocal state, idx
        prev_atomic = state["last_atomic"]
        chunk = _emit(state, book_id, idx, counter)
        state = _new_state(heading_path)
        if chunk is None:
            return
        chunks.append(chunk)
        idx += 1
        # Overlap: carry tail sentences into the fresh state, but never across
        # an atomic boundary.
        if overlap > 0 and not prev_atomic:
            tail = _tail_overlap(chunk.text, overlap, counter)
            if tail:
                state["texts"].append(tail)
                state["tok"] += counter(tail)

    for u in units:
        if u.kind == "image":
            state["images"].extend(u.image_refs)
            state["pages"].append(u.page)
            if u.order is not None:
                state["orders"].append(u.order)
            continue

        if u.heading:
            heading_path = [u.text]  # flat single-level path for the thin slice

        cost = counter(u.text)
        if state["texts"] and state["tok"] + cost > target:
            flush_and_reset()
        _add(state, u, cost)
        if u.atomic and state["tok"] > max_tokens:
            # Atomic block alone exceeds the ceiling -> close it as its own
            # (oversized) chunk.
            flush_and_reset()

    flush_and_reset()
    return chunks
