# src/eval/gold.py
from __future__ import annotations

from pathlib import Path

import yaml

from .schema import GoldItem

_REQUIRED = ("id", "question", "book_id", "pages")


def load_gold(path) -> list[GoldItem]:
    """Load and validate a YAML gold set (list of question/pages items)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"gold file {path}: expected a list, got {type(raw).__name__}")

    items: list[GoldItem] = []
    for i, entry in enumerate(raw):
        where = entry["id"] if isinstance(entry, dict) and "id" in entry else f"#{i}"
        if not isinstance(entry, dict):
            raise ValueError(f"gold item {where}: expected a mapping")
        for fld in _REQUIRED:
            if fld not in entry:
                raise ValueError(f"gold item {where}: missing required field '{fld}'")
        pages = entry["pages"]
        if (not isinstance(pages, list) or not pages
                or not all(isinstance(p, int) for p in pages)):
            raise ValueError(f"gold item {where}: 'pages' must be a non-empty list of ints")
        items.append(GoldItem(
            id=str(entry["id"]),
            question=entry["question"],
            book_id=entry["book_id"],
            pages=pages,
            note=entry.get("note"),
        ))
    return items


_XL_CELLS = (
    ("ru2ru", "RU->RU", "ru_question", "ru"),
    ("ru2en", "RU->EN", "ru_question", "en"),
    ("en2ru", "EN->RU", "en_question", "ru"),
    ("en2en", "EN->EN", "en_question", "en"),
)


def _xl_target(entry, side, where):
    t = entry.get(side)
    if not isinstance(t, dict) or "book_id" not in t:
        raise ValueError(f"concept {where}: '{side}' must be a mapping with 'book_id'")
    pages = t.get("pages")
    if (not isinstance(pages, list) or not pages
            or not all(isinstance(p, int) for p in pages)):
        raise ValueError(f"concept {where}: '{side}.pages' must be a non-empty list of ints")
    return t["book_id"], pages


def load_crosslingual_gold(path) -> list[GoldItem]:
    """Load concept-level cross-lingual gold and expand each concept into four
    single-book measurement units tagged by cell (RU->RU / RU->EN / EN->RU / EN->EN)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"gold file {path}: expected a list, got {type(raw).__name__}")

    items: list[GoldItem] = []
    for i, entry in enumerate(raw):
        where = entry["concept"] if isinstance(entry, dict) and "concept" in entry else f"#{i}"
        if not isinstance(entry, dict):
            raise ValueError(f"concept {where}: expected a mapping")
        for fld in ("concept", "ru_question", "en_question", "ru", "en"):
            if fld not in entry:
                raise ValueError(f"concept {where}: missing required field '{fld}'")
        ru_book, ru_pages = _xl_target(entry, "ru", where)
        en_book, en_pages = _xl_target(entry, "en", where)
        side_data = {"ru": (ru_book, ru_pages), "en": (en_book, en_pages)}
        for suffix, cell, q_field, side in _XL_CELLS:
            book_id, pages = side_data[side]
            items.append(GoldItem(
                id=f"{entry['concept']}__{suffix}",
                question=entry[q_field],
                book_id=book_id,
                pages=pages,
                note=entry.get("note"),
                cell=cell,
            ))
    return items


def load_onelang_gold(path) -> list[GoldItem]:
    """Load 'one-language-only' gold: each concept lives in a SINGLE book/language
    (no same-language counterpart in the other book). Expands into 2 units — the
    same-language control and the cross-lingual unit (question in the other
    language). Cells: ``RU->{lang}`` and ``EN->{lang}`` where ``lang`` is the book's."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"gold file {path}: expected a list, got {type(raw).__name__}")

    items: list[GoldItem] = []
    for i, entry in enumerate(raw):
        where = entry["concept"] if isinstance(entry, dict) and "concept" in entry else f"#{i}"
        if not isinstance(entry, dict):
            raise ValueError(f"concept {where}: expected a mapping")
        for fld in ("concept", "lang", "book_id", "pages", "ru_question", "en_question"):
            if fld not in entry:
                raise ValueError(f"concept {where}: missing required field '{fld}'")
        pages = entry["pages"]
        if (not isinstance(pages, list) or not pages
                or not all(isinstance(p, int) for p in pages)):
            raise ValueError(f"concept {where}: 'pages' must be a non-empty list of ints")
        lang = str(entry["lang"]).upper()
        for qlang, q_field in (("RU", "ru_question"), ("EN", "en_question")):
            items.append(GoldItem(
                id=f"{entry['concept']}__{qlang.lower()}",
                question=entry[q_field],
                book_id=entry["book_id"],
                pages=pages,
                note=entry.get("note"),
                cell=f"{qlang}->{lang}",
            ))
    return items
