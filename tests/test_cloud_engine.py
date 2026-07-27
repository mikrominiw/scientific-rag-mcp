import json
from pathlib import Path

import pymupdf

from src.parse.cache import Cache
from src.parse.config import CloudConfig
from src.parse.engines import cloud_vl
from src.parse.engines.cloud_vl import QuotaExceeded
from src.parse.schema import Page

RESULT = json.loads(
    (Path(__file__).parent / "fixtures" / "cloud_page169.json").read_text(encoding="utf-8")
)
_LPR = RESULT["layoutParsingResults"][0]


def _jsonl(n_pages: int) -> str:
    # The real cloud packs all pages into ONE JSONL line: layoutParsingResults
    # holds one entry per page. Mirror that here.
    return json.dumps({"result": {"layoutParsingResults": [_LPR] * n_pages}})


def _make_pdf(path, n):
    doc = pymupdf.open()
    for _ in range(n):
        doc.new_page()
    doc.save(path)
    doc.close()


def _parser(tmp_path):
    return cloud_vl.CloudVLParser(
        config=CloudConfig(token="t", job_url="http://x/jobs"),
        cache=Cache(root=tmp_path / "parsed"),
    )


def _mock_cloud(monkeypatch, parser, jsonl):
    monkeypatch.setattr(parser, "_submit_job", lambda sub_pdf: "job123")
    monkeypatch.setattr(parser, "_poll_until_done", lambda job_id: "http://x/result.jsonl")
    monkeypatch.setattr(parser, "_download_text", lambda url: jsonl)
    monkeypatch.setattr(parser, "_download_images", lambda book_id, lpr: None)


def test_extract_pages_maps_jsonl_back_to_page_numbers(tmp_path, monkeypatch):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, 6)
    parser = _parser(tmp_path)

    # one line, two page-entries, for two NON-sequential requested pages
    _mock_cloud(monkeypatch, parser, _jsonl(2))

    pages = parser._extract_pages(pdf, "doc", [1, 5])
    # entry 0 -> page 1, entry 1 -> page 5 (not a 0..n range)
    assert [p.page_number for p in pages] == [1, 5]
    assert all(p.engine == "cloud" for p in pages)


def test_extract_pages_drops_batch_on_line_count_mismatch(tmp_path, monkeypatch, caplog):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, 3)
    parser = _parser(tmp_path)

    # only 2 page-entries returned for 3 requested pages -> must not misattribute
    _mock_cloud(monkeypatch, parser, _jsonl(2))

    with caplog.at_level("WARNING"):
        pages = parser._extract_pages(pdf, "doc", [1, 2, 3])
    assert pages == []
    assert "dropping batch" in caplog.text


def test_extract_pages_chunks_by_max_pages(tmp_path, monkeypatch):
    parser = _parser(tmp_path)
    seen = []

    def fake_chunk(pdf, book_id, chunk):
        seen.append(list(chunk))
        return [Page(book_id, n, "", [], "cloud") for n in chunk]

    monkeypatch.setattr(parser, "_extract_chunk", fake_chunk)
    pages = parser._extract_pages("x.pdf", "doc", list(range(1, 251)))

    assert [len(c) for c in seen] == [100, 100, 50]   # split into <=100 chunks
    assert [p.page_number for p in pages] == list(range(1, 251))


def test_extract_pages_stops_on_quota(tmp_path, monkeypatch, caplog):
    parser = _parser(tmp_path)
    calls = {"n": 0}

    def fake_chunk(pdf, book_id, chunk):
        calls["n"] += 1
        if calls["n"] == 2:
            raise QuotaExceeded()
        return [Page(book_id, n, "", [], "cloud") for n in chunk]

    monkeypatch.setattr(parser, "_extract_chunk", fake_chunk)
    with caplog.at_level("WARNING"):
        pages = parser._extract_pages("x.pdf", "doc", list(range(1, 251)))

    assert len(pages) == 100          # only the first chunk survived
    assert "quota" in caplog.text.lower()


def test_extract_pages_reports_progress_per_chunk(tmp_path, monkeypatch):
    parser = _parser(tmp_path)
    seen = []

    def fake_chunk(pdf, book_id, chunk):
        return [Page(book_id, n, "", [], "cloud") for n in chunk]

    monkeypatch.setattr(parser, "_extract_chunk", fake_chunk)
    parser._extract_pages("x.pdf", "doc", list(range(1, 251)),
                          on_progress=lambda done, total: seen.append((done, total)))

    assert seen == [(100, 250), (200, 250), (250, 250)]
