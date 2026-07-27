from __future__ import annotations

from pathlib import Path

from .base import Parser
from .cache import Cache, book_id_from_path
from .config import CloudConfig
from .engines.cloud_vl import CloudVLParser
from .engines.structurev3 import StructureV3Parser
from .schema import Block, Page

__all__ = ["Parser", "Page", "Block", "make_parser", "parse"]


def make_parser(engine: str = "cloud", *, cache: Cache | None = None,
                cloud_config: CloudConfig | None = None) -> Parser:
    """Build a parser for the given engine ("cloud" or "structurev3").

    Pass a custom ``cache`` (root dir) or ``cloud_config`` (token/url) here.
    For batch use, build once and reuse — the local engine's pipeline is
    expensive to construct.
    """
    if engine == "cloud":
        return CloudVLParser(config=cloud_config, cache=cache)
    if engine == "structurev3":
        return StructureV3Parser(cache=cache)
    raise ValueError(f"unknown engine: {engine!r}")


def parse(pdf, book_id: str | None = None, engine: str = "cloud", on_progress=None) -> list[Page]:
    """One-shot convenience: parse a PDF into per-page Pages.

    Uses the default cache root and (for cloud) the ``.env`` token. For a custom
    cache/config or to reuse a parser across calls, use ``make_parser`` instead.
    ``book_id`` defaults to the normalized PDF filename. ``on_progress(done,
    total)`` is called as pages complete (cache hits count as instant progress).
    """
    pdf = Path(pdf)
    book_id = book_id or book_id_from_path(pdf)
    return make_parser(engine).parse(pdf, book_id, on_progress=on_progress)
