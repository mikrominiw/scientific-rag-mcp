from src.chunk.cache import ChunkCache
from src.chunk.schema import Chunk


def _chunk(idx, text="hello world"):
    return Chunk("bk", idx, text, 2, 1, 1, 1, 1, ["§1"], ["text"], [])


def test_save_roundtrip_and_paths(tmp_path):
    cache = ChunkCache(root=tmp_path)
    c = _chunk(7)
    assert not cache.exists("bk", 7)
    cache.save(c)
    assert cache.exists("bk", 7)
    assert cache.load("bk", 7) == c
    assert (tmp_path / "bk" / "chunk_0007.json").exists()
    assert (tmp_path / "bk" / "chunk_0007.md").read_text(encoding="utf-8") == "hello world"


def test_load_all_sorted(tmp_path):
    cache = ChunkCache(root=tmp_path)
    cache.save(_chunk(0, "a"))
    cache.save(_chunk(10, "b"))
    cache.save(_chunk(2, "c"))
    loaded = cache.load_all("bk")
    assert [c.chunk_index for c in loaded] == [0, 2, 10]


def test_load_all_missing_book_is_empty(tmp_path):
    assert ChunkCache(root=tmp_path).load_all("nope") == []
