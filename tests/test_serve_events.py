def test_format_sse_encodes_event_and_json_data():
    from src.serve.events import format_sse

    out = format_sse("retrieval", {"n_results": 2})
    assert out == 'event: retrieval\ndata: {"n_results": 2}\n\n'


def test_format_sse_keeps_non_ascii_readable():
    from src.serve.events import format_sse

    out = format_sse("answer", {"text": "ответ"})
    assert "ответ" in out
    assert out.endswith("\n\n")
