# src/serve/schemas.py
from __future__ import annotations

from pydantic import BaseModel


class AnswerRequest(BaseModel):
    question: str
    book_id: str | None = None
    top_k: int | None = None
