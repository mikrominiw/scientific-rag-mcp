"""The four-stage ingestion pipeline for one uploaded PDF: parse (cloud engine
only -- see design spec) -> chunk -> index (network embedder, so this doesn't
load a second local GPU model alongside serve's own retriever). Runs inside
the single ingest worker thread (src/ingest/worker.py), never concurrently
with itself."""
from __future__ import annotations

import pymupdf

from src.chunk import chunk_pages
from src.embed_service.config import EmbedServiceConfig
from src.index import embedder_from_config, index_chunks
from src.parse import parse

from .jobs import JobStore


def run_ingest_job(job_id: str, pdf_path: str, book_id: str, store: JobStore) -> None:
    with pymupdf.open(pdf_path) as doc:
        pages_total = doc.page_count
    store.update(job_id, status="parsing", pages_total=pages_total)

    def on_progress(done: int, _total: int) -> None:
        store.update(job_id, pages_done=done)

    pages = parse(pdf_path, book_id, engine="cloud", on_progress=on_progress)
    if len(pages) != pages_total:
        raise RuntimeError(
            f"parsed {len(pages)}/{pages_total} pages for book_id={book_id!r} "
            "(transient network error, or the cloud parser's daily quota was "
            "exhausted mid-book); re-submit the same book_id and file later -- "
            "already-parsed pages are cached and will not be re-fetched"
        )

    store.update(job_id, status="chunking")
    chunks = chunk_pages(pages, book_id=book_id)

    store.update(job_id, status="indexing")
    embedder = embedder_from_config(EmbedServiceConfig.from_env_file())
    index_chunks(chunks, embedder=embedder)

    store.update(job_id, status="done", chunks_indexed=len(chunks))
