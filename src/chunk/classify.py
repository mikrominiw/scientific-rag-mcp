from __future__ import annotations

import re

# Layout-only labels emitted by the parser (see src/parse/engines/_common.py).
NOISE_TYPES = frozenset({"header", "number"})   # noise only when order is None (page furniture)
IMAGE_TYPES = frozenset({"chart", "figure", "image"})
ATOMIC_TYPES = frozenset({"formula", "table"})

# Pull an imgs/... path out of an <img src="..."> tag or a ![](...) markdown image.
_IMG_PATH_RE = re.compile(r"""(?:src=["']|\]\()\s*(imgs/[^"')\s>]+)""")


def is_noise(block) -> bool:
    return block.type in NOISE_TYPES and block.order is None


def is_image(block) -> bool:
    return block.type in IMAGE_TYPES


def is_atomic(block) -> bool:
    return block.type in ATOMIC_TYPES


def is_heading(block) -> bool:
    # A "header" that carries a reading order is an in-flow section title, not page furniture.
    return block.type == "header" and block.order is not None


def extract_image_paths(content: str) -> list[str]:
    return _IMG_PATH_RE.findall(content or "")
