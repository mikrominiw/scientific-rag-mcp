# tests/test_query_prompt.py
from src.query.prompt import ANSWER_JSON_SCHEMA, build, parse
from src.query.schema import Source


def _src(n, page_start=10, page_end=10, heading=None):
    return Source(n=n, book_id="zorich", chunk_index=n, page_start=page_start,
                  page_end=page_end, heading_path=heading or [], text=f"body {n}", score=1.0)


def test_build_numbers_blocks_and_includes_metadata():
    system, user = build("Что такое предел?", [_src(1, 10, 12, ["Гл.1", "Пределы"]), _src(2)])
    assert "Что такое предел?" in user
    assert "[1]" in user and "[2]" in user
    assert "zorich" in user
    assert "с. 10–12" in user           # page range rendered
    assert "с. 10" in user              # single page rendered
    assert "Гл.1 / Пределы" in user     # heading path rendered
    assert "body 1" in user and "body 2" in user
    assert isinstance(system, str) and system.strip()


def test_json_schema_shape():
    props = ANSWER_JSON_SCHEMA["schema"]["properties"]
    assert set(props) == {"answer", "used_source_ids"}


def test_parse_valid_json_maps_used_sources():
    sources = [_src(1), _src(2), _src(3)]
    raw = '{"answer": "Предел — это ...", "used_source_ids": [1, 3]}'
    text, used = parse(raw, sources)
    assert text == "Предел — это ..."
    assert [s.n for s in used] == [1, 3]


def test_parse_drops_unknown_ids():
    sources = [_src(1)]
    text, used = parse('{"answer": "x", "used_source_ids": [1, 99]}', sources)
    assert [s.n for s in used] == [1]


def test_parse_broken_json_falls_back_to_raw():
    sources = [_src(1)]
    text, used = parse("not json at all", sources)
    assert text == "not json at all"
    assert used == []


def test_parse_valid_json_but_not_object_falls_back():
    sources = [_src(1)]
    for raw in ("null", "[]", "42", '"a string"'):
        text, used = parse(raw, sources)
        assert text == raw
        assert used == []


def test_parse_skips_noninteger_ids_without_dropping_answer():
    sources = [_src(1), _src(2)]
    text, used = parse('{"answer": "ok", "used_source_ids": [1, "1.5", null, 2]}', sources)
    assert text == "ok"
    assert [s.n for s in used] == [1, 2]


def test_parse_recovers_from_unescaped_latex_backslashes():
    # Models generating inline LaTeX (\mathbb, \varepsilon, ...) in json_object
    # mode (no strict grammar, unlike json_schema) often forget to double the
    # backslash; json.loads would otherwise reject \m, \v, \e as bad escapes.
    sources = [_src(1)]
    raw = r'{"answer": "Предел $f:E\to\mathbb{R}$, $\varepsilon>0$", "used_source_ids": [1]}'
    text, used = parse(raw, sources)
    assert text == r"Предел $f:E\to\mathbb{R}$, $\varepsilon>0$"
    assert [s.n for s in used] == [1]


def test_parse_wellformed_empty_answer_stays_empty():
    # A well-formed object with an empty "answer" is the model's (degenerate)
    # answer; we keep text empty rather than dumping the raw JSON, and still
    # map any cited ids. Pins the intended behavior against regression.
    sources = [_src(1)]
    text, used = parse('{"answer": "", "used_source_ids": [1]}', sources)
    assert text == ""
    assert [s.n for s in used] == [1]
