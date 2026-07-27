from __future__ import annotations

from pydantic import BaseModel


class EmbedRequest(BaseModel):
    texts: list[str]
    is_query: bool = False


class EmbedResponseItem(BaseModel):
    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]


class EmbedResponse(BaseModel):
    embeddings: list[EmbedResponseItem]


class RerankRequest(BaseModel):
    query: str
    passages: list[str]


class RerankResponse(BaseModel):
    scores: list[float]
