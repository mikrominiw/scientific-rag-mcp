# tests/test_mcp.py
def test_mcpconfig_defaults_when_env_missing(tmp_path):
    from src.mcp.config import MCPConfig

    cfg = MCPConfig.from_env_file(tmp_path / "absent.env")
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8000
    assert cfg.default_top_k == 10
    assert cfg.max_top_k == 50


class FakeCountStore:
    def __init__(self, counts):
        self.counts = counts

    def count(self, book_id=None):
        return self.counts.get(book_id, 0)


def test_book_catalog_lists_only_indexed_books():
    from src.mcp.books import book_catalog

    store = FakeCountStore({"zorich_v1": 1472, "lebl": 722})  # zorich_v2 -> 0
    cat = book_catalog(store)
    assert {b["book_id"] for b in cat} == {"zorich_v1", "lebl"}
    lebl = next(b for b in cat if b["book_id"] == "lebl")
    assert lebl["language"] == "en"
    assert lebl["chunks"] == 722
    assert "title" in lebl


from src.query.schema import Source  # noqa: E402


class FakeRetriever:
    def __init__(self, sources):
        self.sources = sources
        self.last = None

    def search(self, query, *, top_k, book_id=None):
        self.last = {"query": query, "top_k": top_k, "book_id": book_id}
        return self.sources[:top_k]


def _src(n, book, ci, ps, pe, text, score):
    return Source(n=n, book_id=book, chunk_index=ci, page_start=ps, page_end=pe,
                  heading_path=["H"], text=text, score=score)


def test_search_fragments_formats_clips_and_threads_book_id():
    from src.mcp.service import search_fragments

    srcs = [_src(1, "zorich_v1", 10, 159, 160, "txt", 0.9),
            _src(2, "lebl", 20, 5, 5, "t2", 0.5)]
    r = FakeRetriever(srcs)
    out = search_fragments(r, "q", 100, "lebl", max_top_k=50)
    assert r.last["top_k"] == 50          # clipped to max_top_k
    assert r.last["book_id"] == "lebl"    # threaded through
    assert out[0]["pages"] == "159–160"   # range
    assert out[1]["pages"] == "5"         # single page
    assert out[0]["book_id"] == "zorich_v1" and out[0]["text"] == "txt"
    assert out[0]["score"] == 0.9 and out[0]["chunk_index"] == 10


def test_search_fragments_empty_query_returns_empty():
    from src.mcp.service import search_fragments

    r = FakeRetriever([_src(1, "b", 1, 1, 1, "x", 0.1)])
    assert search_fragments(r, "   ", 10, None, max_top_k=50) == []


def test_search_fragments_min_clips_to_one():
    from src.mcp.service import search_fragments

    r = FakeRetriever([_src(1, "b", 1, 1, 1, "x", 0.1)])
    search_fragments(r, "q", 0, None, max_top_k=50)
    assert r.last["top_k"] == 1


def test_server_module_registers_tools():
    from src.mcp import server

    assert callable(server.search)
    assert callable(server.list_books)
