from __future__ import annotations

import threading
import time

from .schema import Job


class JobStore:
    """In-memory job_id -> Job registry, thread-safe. Does not survive a
    process restart -- a deliberate simplification, not an oversight (see
    DECISIONS.md)."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, book_id: str) -> Job:
        job = Job(book_id=book_id)
        with self._lock:
            self._jobs[job.job_id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update(self, job_id: str, **fields) -> None:
        with self._lock:
            job = self._jobs[job_id]
            for key, value in fields.items():
                setattr(job, key, value)
            job.updated_at = time.time()
