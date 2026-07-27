# tests/test_agent_sources.py
import json

from src.agent.sources import dedupe_sources, parse_search_result


def _frag(book_id, chunk_index, text="t", score=0.9):
    return {"book_id": book_id, "chunk_index": chunk_index, "page_start": 1,
            "page_end": 1, "heading_path": [], "text": text, "score": score}


def test_parse_search_result_accepts_list_of_dicts():
    raw = [_frag("a", 1)]
    assert parse_search_result(raw) == raw


def test_parse_search_result_accepts_json_string():
    raw = ('[{"book_id": "a", "chunk_index": 1, "page_start": 1, "page_end": 1, '
           '"heading_path": [], "text": "t", "score": 0.9}]')
    out = parse_search_result(raw)
    assert out == [_frag("a", 1)]


def test_parse_search_result_accepts_mcp_content_block_list():
    # Real langchain-mcp-adapters shape observed against a live server: FastMCP
    # serializes a list-returning tool into one TextContent block per element,
    # each block's "text" holding that element's JSON.
    frag = _frag("a", 1)
    raw = [{"type": "text", "text": json.dumps(frag), "id": "lc_abc"}]
    assert parse_search_result(raw) == [frag]


def test_parse_search_result_accepts_content_block_with_list_of_fragments():
    # Hypothetical 4th shape: a single TextContent block whose "text" is itself
    # a JSON-encoded list of fragments (not one fragment per block).
    frags = [_frag("a", 1), _frag("b", 2)]
    raw = [{"type": "text", "text": json.dumps(frags), "id": "lc_x"}]
    assert parse_search_result(raw) == frags


def test_parse_search_result_returns_empty_on_unrecognized_shape():
    assert parse_search_result(None) == []
    assert parse_search_result("not json") == []
    assert parse_search_result(42) == []


def test_dedupe_sources_dedupes_by_book_and_chunk_and_numbers_in_first_seen_order():
    log = [_frag("a", 1, text="x"), _frag("b", 5, text="y"), _frag("a", 1, text="x")]
    sources = dedupe_sources(log)
    assert [s.n for s in sources] == [1, 2]
    assert [s.book_id for s in sources] == ["a", "b"]
    assert [s.chunk_index for s in sources] == [1, 5]


def test_dedupe_sources_empty_log():
    assert dedupe_sources([]) == []


def test_dedupe_sources_skips_malformed_fragment_missing_a_key():
    # no "text"/"score"
    malformed = {"book_id": "a", "chunk_index": 1, "page_start": 1, "page_end": 1, "heading_path": []}
    log = [malformed, _frag("b", 2)]
    sources = dedupe_sources(log)
    assert [s.n for s in sources] == [1]
    assert [s.book_id for s in sources] == ["b"]
