import pymupdf

from src.parse.base import Parser
from src.parse.cache import Cache
from src.parse.schema import Page


def _make_pdf(path, n_pages):
    doc = pymupdf.open()
    for _ in range(n_pages):
        doc.new_page()
    doc.save(path)
    doc.close()


class FakeParser(Parser):
    def __init__(self, cache):
        super().__init__(cache=cache)
        self.asked_for = None

    def _extract_pages(self, pdf, book_id, page_numbers, on_progress=None):
        self.asked_for = list(page_numbers)
        if on_progress:
            on_progress(len(page_numbers), len(page_numbers))
        return [Page(book_id, n, f"md{n}", [], "fake") for n in page_numbers]


def test_parse_skips_cached_and_returns_ordered(tmp_path):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, 3)  # pages 1,2,3
    cache = Cache(root=tmp_path / "parsed")
    cache.save(Page("doc", 1, "cached", [], "fake"))  # page 1 pre-cached

    parser = FakeParser(cache)
    pages = parser.parse(pdf, book_id="doc")

    assert parser.asked_for == [2, 3]                      # page 1 skipped
    assert [p.page_number for p in pages] == [1, 2, 3]     # full, ordered
    assert pages[0].markdown == "cached"                   # came from cache
    assert cache.exists("doc", 2) and cache.exists("doc", 3)  # fresh saved


class PartialParser(Parser):
    """Simulates page 2 failing inside the engine: it is not returned."""

    def _extract_pages(self, pdf, book_id, page_numbers, on_progress=None):
        return [Page(book_id, n, f"md{n}", [], "fake") for n in page_numbers if n != 2]


def test_parse_omits_failed_pages_without_crashing(tmp_path, caplog):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, 3)  # pages 1,2,3
    parser = PartialParser(Cache(root=tmp_path / "parsed"))

    with caplog.at_level("WARNING"):
        pages = parser.parse(pdf, book_id="doc")

    assert [p.page_number for p in pages] == [1, 3]   # page 2 dropped, no crash
    assert not parser.cache.exists("doc", 2)          # not cached -> re-run retries it
    assert "Pages not parsed" in caplog.text and "2" in caplog.text  # skipped page logged


def test_parse_reports_cumulative_progress_including_cached(tmp_path):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, 3)  # pages 1,2,3
    cache = Cache(root=tmp_path / "parsed")
    cache.save(Page("doc", 1, "cached", [], "fake"))  # page 1 pre-cached

    parser = FakeParser(cache)
    events = []
    parser.parse(pdf, book_id="doc", on_progress=lambda done, total: events.append((done, total)))

    # first call reports the cache hit alone (1/3), before any fresh work;
    # FakeParser's _extract_pages reports all-at-once for the 2 missing pages -> (3, 3)
    assert events[0] == (1, 3)
    assert events[-1] == (3, 3)


def test_parse_works_without_on_progress(tmp_path):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, 2)
    parser = FakeParser(Cache(root=tmp_path / "parsed"))

    pages = parser.parse(pdf, book_id="doc")  # no on_progress -- must not raise

    assert [p.page_number for p in pages] == [1, 2]
