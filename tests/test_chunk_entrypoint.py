from types import SimpleNamespace

from src.chunk import chunk_pages, load_chunks
from src.chunk.cache import ChunkCache


def WORDS(s):
    return len(s.split())


def B(type, content, order):
    return SimpleNamespace(type=type, content=content, order=order)


def P(book_id, page_number, blocks):
    return SimpleNamespace(book_id=book_id, page_number=page_number, blocks=blocks)


def _pages():
    return [
        P("bk", 1, [B("header", "§ 2", None), B("text", "alpha beta", 1), B("text", "gamma delta", 2)]),
        P("bk", 2, [B("text", "epsilon zeta", 1)]),
    ]


def test_chunk_pages_basic(tmp_path):
    chunks = chunk_pages(_pages(), target_tokens=4, max_tokens=8, overlap_tokens=0,
                         token_counter=WORDS, cache=ChunkCache(root=tmp_path))
    assert chunks[0].book_id == "bk"
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    # book_id inferred from first page; noise dropped
    assert "§ 2" not in chunks[0].text


def test_chunk_pages_empty_returns_empty():
    assert chunk_pages([], token_counter=WORDS) == []


def test_chunk_pages_writes_cache_and_load_chunks_reads_it(tmp_path):
    cache = ChunkCache(root=tmp_path)
    written = chunk_pages(_pages(), target_tokens=4, max_tokens=8, overlap_tokens=0,
                          token_counter=WORDS, cache=cache)
    reloaded = load_chunks("bk", cache=cache)
    assert reloaded == written


def test_chunk_pages_skips_existing_cache_files(tmp_path):
    cache = ChunkCache(root=tmp_path)
    chunk_pages(_pages(), target_tokens=4, max_tokens=8, overlap_tokens=0,
                token_counter=WORDS, cache=cache)
    mtime = (tmp_path / "bk" / "chunk_0000.json").stat().st_mtime_ns
    # second run must not rewrite an existing file
    chunk_pages(_pages(), target_tokens=4, max_tokens=8, overlap_tokens=0,
                token_counter=WORDS, cache=cache)
    assert (tmp_path / "bk" / "chunk_0000.json").stat().st_mtime_ns == mtime
