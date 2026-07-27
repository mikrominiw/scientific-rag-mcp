# src/index/embedder.py
from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from .gpu_lock import GPU_LOCK
from .schema import ChunkEmbedding

if TYPE_CHECKING:
    from src.embed_service.config import EmbedServiceConfig


def lexical_weights_to_sparse(lw) -> tuple[list[int], list[float]]:
    """Convert BGE-M3 ``lexical_weights`` ({token_id: weight}) to (indices, values).

    Drops zero weights. Token ids may be str or int keys.
    """
    indices: list[int] = []
    values: list[float] = []
    for token, weight in lw.items():
        w = float(weight)
        if w == 0.0:
            continue
        indices.append(int(token))
        values.append(w)
    return indices, values


class Embedder(ABC):
    """Swappable embedding engine. ``is_query`` lets future models apply a query
    prefix; BGE-M3 retrieval is symmetric and ignores it."""

    @abstractmethod
    def embed_texts(self, texts: list[str], *, is_query: bool = False) -> list[ChunkEmbedding]:
        ...

    def embed_colbert(self, texts: list[str], *, max_length: int | None = None):
        """Return per-text ColBERT token matrices (list of (num_tokens, dim) arrays).
        Optional for engines that lack late-interaction vectors."""
        raise NotImplementedError("this embedder does not produce colbert vectors")


class BGEM3Embedder(Embedder):
    """BGE-M3 via FlagEmbedding. Lazy: the model loads on first ``embed_texts``,
    so constructing/importing is cheap and offline. Auto-detects CUDA, falls back
    to CPU. ``max_length=1024`` matches the chunker's hard token ceiling so the
    largest atomic chunks are not truncated."""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str | None = None,
                 use_fp16: bool = True, max_length: int = 1024) -> None:
        self._name = model_name
        self._device = device
        self._use_fp16 = use_fp16
        self._max_length = max_length
        self._model = None
        self._lock = threading.Lock()

    def _ensure(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from FlagEmbedding import BGEM3FlagModel  # heavy import, deferred

                    device = self._device
                    if device is None:
                        import torch

                        device = "cuda:0" if torch.cuda.is_available() else "cpu"
                    fp16 = self._use_fp16 and device != "cpu"
                    self._model = BGEM3FlagModel(self._name, use_fp16=fp16, devices=[device])
        return self._model

    def embed_texts(self, texts: list[str], *, is_query: bool = False) -> list[ChunkEmbedding]:
        model = self._ensure()
        # The forward pass itself, not just the lazy load, must be serialized --
        # and against every other GPU model in the process (see gpu_lock.py):
        # a per-instance lock alone still let this overlap with a concurrent
        # BGEReranker.compute_score() call and segfault a 6GB GPU.
        with GPU_LOCK:
            out = model.encode(
                list(texts),
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
                max_length=self._max_length,
            )
        result: list[ChunkEmbedding] = []
        for dense, lw in zip(out["dense_vecs"], out["lexical_weights"]):
            idx, val = lexical_weights_to_sparse(lw)
            result.append(ChunkEmbedding(dense=[float(x) for x in dense],
                                         sparse_indices=idx, sparse_values=val))
        return result

    def embed_colbert(self, texts: list[str], *, max_length: int | None = None):
        import numpy as np

        model = self._ensure()
        with GPU_LOCK:
            out = model.encode(
                list(texts),
                return_dense=False,
                return_sparse=False,
                return_colbert_vecs=True,
                max_length=max_length or self._max_length,
            )
        return [np.asarray(v, dtype=float) for v in out["colbert_vecs"]]


class NetworkEmbedder(Embedder):
    """HTTP client for src.embed_service.app's /embed endpoint -- same
    Embedder contract as BGEM3Embedder, calling a separate process instead
    of loading the model locally. embed_colbert is intentionally not
    implemented: ColBERTReranker is not wired into production (cross-encoder
    remains the reranker of record -- it beat ColBERT on the measured eval,
    see DECISIONS.md)."""

    def __init__(self, *, host: str = "127.0.0.1", port: int = 8090, timeout: float = 120.0,
                 client=None) -> None:
        self._host = host
        self._port = port
        self._timeout = timeout
        self._client = client

    def _c(self):
        if self._client is None:
            import httpx

            self._client = httpx.Client(base_url=f"http://{self._host}:{self._port}",
                                         timeout=self._timeout)
        return self._client

    def embed_texts(self, texts: list[str], *, is_query: bool = False) -> list[ChunkEmbedding]:
        resp = self._c().post("/embed", json={"texts": list(texts), "is_query": is_query})
        resp.raise_for_status()
        data = resp.json()["embeddings"]
        return [
            ChunkEmbedding(dense=item["dense"], sparse_indices=item["sparse_indices"],
                          sparse_values=item["sparse_values"])
            for item in data
        ]


def embedder_from_config(config: "EmbedServiceConfig") -> Embedder:
    """Factory: NetworkEmbedder when the embed-service microservice is
    enabled (config.enabled), else the local BGEM3Embedder (unchanged
    default). The EmbedServiceConfig import is TYPE_CHECKING-only so this
    module doesn't need a real runtime import of src.embed_service --
    there's no actual circular-import risk (embed_service.config only
    imports from src.index.config), this just avoids callers needing to
    import embed_service purely to call this factory."""
    if config.enabled:
        return NetworkEmbedder(host=config.host, port=config.port)
    return BGEM3Embedder()
