import pytest

from src.ingest.jobs import JobStore
from src.ingest.pipeline import run_ingest_job


class _FakePage:
    def __init__(self, n):
        self.page_number = n


class _FakeChunk:
    pass


def _fake_pymupdf_open(monkeypatch, n_pages):
    class _FakeDoc:
        page_count = n_pages

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("pymupdf.open", lambda path: _FakeDoc())


def test_run_ingest_job_updates_stages_in_order(monkeypatch, tmp_path):
    _fake_pymupdf_open(monkeypatch, 3)
    store = JobStore()
    job = store.create("doc")

    stages = []
    orig_update = store.update

    def tracking_update(job_id, **fields):
        if "status" in fields:
            stages.append(fields["status"])
        orig_update(job_id, **fields)

    monkeypatch.setattr(store, "update", tracking_update)

    def fake_parse(pdf_path, book_id, *, engine, on_progress=None):
        assert engine == "cloud"
        on_progress(3, 3)
        return [_FakePage(1), _FakePage(2), _FakePage(3)]

    def fake_chunk_pages(pages, *, book_id):
        return [_FakeChunk(), _FakeChunk()]

    def fake_index_chunks(chunks, *, embedder):
        assert len(chunks) == 2

    monkeypatch.setattr("src.ingest.pipeline.parse", fake_parse)
    monkeypatch.setattr("src.ingest.pipeline.chunk_pages", fake_chunk_pages)
    monkeypatch.setattr("src.ingest.pipeline.index_chunks", fake_index_chunks)
    monkeypatch.setattr("src.ingest.pipeline.embedder_from_config", lambda config: "fake-embedder")

    run_ingest_job(job.job_id, str(tmp_path / "doc.pdf"), "doc", store)

    final = store.get(job.job_id)
    assert stages == ["parsing", "chunking", "indexing", "done"]
    assert final.pages_total == 3
    assert final.pages_done == 3
    assert final.chunks_indexed == 2
    assert final.error is None


def test_run_ingest_job_raises_when_pages_are_missing(monkeypatch, tmp_path):
    """A silent partial parse (e.g. cloud daily quota hit mid-book) does not
    raise inside Parser.parse() -- it just returns fewer pages than requested.
    The pipeline must turn that into a hard failure rather than chunking/
    indexing an incomplete book, matching the design spec's error-handling
    section (failed -> client re-submits the same book_id later)."""
    _fake_pymupdf_open(monkeypatch, 5)
    store = JobStore()
    job = store.create("doc")

    def fake_parse(pdf_path, book_id, *, engine, on_progress=None):
        on_progress(3, 5)
        return [_FakePage(1), _FakePage(2), _FakePage(3)]  # only 3 of 5

    monkeypatch.setattr("src.ingest.pipeline.parse", fake_parse)

    with pytest.raises(RuntimeError, match="3/5"):
        run_ingest_job(job.job_id, str(tmp_path / "doc.pdf"), "doc", store)


def test_run_ingest_job_propagates_pipeline_exceptions(monkeypatch, tmp_path):
    _fake_pymupdf_open(monkeypatch, 1)
    store = JobStore()
    job = store.create("doc")

    def fake_parse(pdf_path, book_id, *, engine, on_progress=None):
        raise ConnectionError("network down")

    monkeypatch.setattr("src.ingest.pipeline.parse", fake_parse)

    with pytest.raises(ConnectionError, match="network down"):
        run_ingest_job(job.job_id, str(tmp_path / "doc.pdf"), "doc", store)
