import importlib.util
from pathlib import Path

import pytest

from src.chunk import chunk_pages

SMOKE = Path("data/parsed/smoke_3pages")

pytestmark = [
    pytest.mark.skipif(not SMOKE.exists(), reason="parse cache data/parsed/smoke_3pages missing"),
    pytest.mark.skipif(importlib.util.find_spec("transformers") is None, reason="transformers not installed"),
]


def _load_smoke_pages():
    from src.parse.cache import Cache  # imports parser package (paddle); fine when data exists
    cache = Cache()
    pages = []
    for jp in sorted(SMOKE.glob("page_*.json")):
        pages.append(cache.load("smoke_3pages", int(jp.stem.split("_")[1])))
    return pages


def test_chunks_smoke_real_tokenizer():
    pages = _load_smoke_pages()
    assert pages, "expected cached smoke pages"

    chunks = chunk_pages(pages, target_tokens=512, max_tokens=1024, overlap_tokens=75)

    assert len(chunks) > 0
    # indices are dense and ordered
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        assert c.token_count > 0
        assert c.token_count <= 1024 or len(c.block_types) == 1  # only a lone atomic block may exceed
        assert c.page_start <= c.page_end
        assert 1 <= c.page_start <= 3
        assert c.text.strip()
