"""The single sequential ingest worker: consumes (job_id, pdf_path) tuples
and runs the pipeline one job at a time (never concurrently -- see design
spec's "Обработка ошибок и жизненный цикл задачи"). Intended to run forever
in a daemon thread started by src/serve/app.py; a None item on the queue
stops the loop (used by tests and, if ever needed, graceful shutdown)."""
from __future__ import annotations

import queue as queue_module
from collections.abc import Callable
from pathlib import Path

from .jobs import JobStore


def run_worker(q: "queue_module.Queue", store: JobStore, *,
                run_job: Callable[[str, str, str, JobStore], None] | None = None) -> None:
    if run_job is None:
        from .pipeline import run_ingest_job
        run_job = run_ingest_job

    while True:
        item = q.get()
        if item is None:
            return
        job_id, pdf_path = item
        try:
            job = store.get(job_id)
            if job is None:
                continue
            run_job(job_id, pdf_path, job.book_id, store)
        except Exception as exc:  # noqa: BLE001 -- any pipeline failure marks the job failed
            store.update(job_id, status="failed", error=str(exc))
        finally:
            Path(pdf_path).unlink(missing_ok=True)
