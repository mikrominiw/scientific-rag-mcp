# src/query/rerank.py
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace

from .schema import Source


def maxsim(q_vecs, d_vecs) -> float:
    """ColBERT late-interaction score: for each query-token vector, take the max
    dot product over the document-token vectors, then sum. BGE-M3 colbert vectors
    are L2-normalized, so dot == cosine. Empty query or document -> 0.0."""
    import numpy as np

    if len(q_vecs) == 0 or len(d_vecs) == 0:
        return 0.0
    q = np.asarray(q_vecs, dtype=float)
    d = np.asarray(d_vecs, dtype=float)
    sim = q @ d.T            # (num_q_tokens, num_d_tokens)
    return float(sim.max(axis=1).sum())


class Reranker(ABC):
    """Swappable cross-encoder. Scores each passage's relevance to the query;
    order of the returned list matches ``passages``."""

    @abstractmethod
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class _HFScorer:
    """Loads bge-reranker-v2-m3 directly via transformers (AutoModelForSequence-
    Classification + fast tokenizer) and scores (query, passage) pairs by the raw
    logit. Used instead of FlagEmbedding.FlagReranker, whose code path calls
    ``tokenizer.prepare_for_model`` — missing on the slow XLM-RoBERTa tokenizer in
    this transformers version (AttributeError)."""

    def __init__(self, model_name: str, device: str | None, use_fp16: bool,
                 max_length: int) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._device = dev
        self._max_length = max_length
        self._tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        if use_fp16 and dev != "cpu":
            model = model.half()
        self._model = model.to(dev).eval()

    def compute_score(self, pairs, normalize=False):  # normalize unused: raw logits rank fine
        import torch

        with torch.no_grad():
            inputs = self._tok(pairs, padding=True, truncation=True,
                               return_tensors="pt", max_length=self._max_length).to(self._device)
            logits = self._model(**inputs, return_dict=True).logits.view(-1).float()
        return logits.tolist()


class BGEReranker(Reranker):
    """bge-reranker-v2-m3 cross-encoder (via transformers). Lazy: the model loads
    on first ``score`` (import/construct stays cheap and offline). Auto CUDA, else
    CPU. ``model`` is injectable for tests (any object exposing ``compute_score``)."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3",
                 device: str | None = None, use_fp16: bool = True,
                 max_length: int = 512, model=None) -> None:
        self._name = model_name
        self._device = device
        self._use_fp16 = use_fp16
        self._max_length = max_length
        self._model = model

    def _ensure(self):
        if self._model is None:
            self._model = _HFScorer(self._name, self._device, self._use_fp16, self._max_length)
        return self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        pairs = [[query, p] for p in passages]
        scores = self._ensure().compute_score(pairs, normalize=False)
        if not isinstance(scores, list):  # single pair -> scalar
            scores = [scores]
        return [float(s) for s in scores]


class ColBERTReranker(Reranker):
    """Late-interaction reranker (BGE-M3 ColBERT vectors, MaxSim). Reuses an
    injected BGEM3Embedder so the model is shared with the retriever's dense path
    (no second BGE-M3 in VRAM). Computes colbert vectors for query + passages on
    the fly and scores each passage by maxsim(query, passage)."""

    def __init__(self, embedder, *, max_length: int = 512) -> None:
        self._embedder = embedder
        self._max_length = max_length

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        qv = self._embedder.embed_colbert([query], max_length=self._max_length)[0]
        dvs = self._embedder.embed_colbert(list(passages), max_length=self._max_length)
        return [maxsim(qv, d) for d in dvs]


class RerankingRetriever:
    """Second-stage reranker: fetch ``fetch_k`` candidates from a base Retriever,
    score them with a Reranker, return the top_k reordered Sources. Same interface
    as Retriever, so it drops into evaluate()/answer() unchanged."""

    def __init__(self, base, reranker: Reranker, *, fetch_k: int = 30) -> None:
        self._base = base
        self._reranker = reranker
        self._fetch_k = fetch_k

    def search(self, question: str, *, top_k: int, book_id: str | None = None) -> list[Source]:
        cands = self._base.search(question, top_k=self._fetch_k, book_id=book_id)
        if not cands:
            return []
        scores = self._reranker.score(question, [c.text for c in cands])
        order = sorted(range(len(cands)), key=lambda i: scores[i], reverse=True)
        out: list[Source] = []
        for n, i in enumerate(order[:top_k], start=1):
            out.append(replace(cands[i], n=n, score=float(scores[i])))
        return out
