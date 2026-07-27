from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field


@dataclass
class Job:
    """In-memory record of one ingestion job. ``status`` doubles as the
    pipeline stage: queued -> parsing -> chunking -> indexing -> done|failed."""

    book_id: str
    job_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: str = "queued"
    pages_done: int = 0
    pages_total: int = 0
    chunks_indexed: int = 0
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
