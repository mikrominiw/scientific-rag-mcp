# src/index/schema.py
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ChunkEmbedding:
    """BGE-M3 output for one chunk: a dense vector + a sparse vector (indices/values)."""

    dense: list[float]
    sparse_indices: list[int] = field(default_factory=list)
    sparse_values: list[float] = field(default_factory=list)
