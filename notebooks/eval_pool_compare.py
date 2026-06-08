# notebooks/eval_pool_compare.py
"""Compare hybrid-pool vs dense-only-pool, base vs reranked, CROSS-BOOK, on the
expanded gold (corpus_v1). Answers: does the dense-only pool regress on the lexical
(LEX) category where sparse is decisive? Measures retrieval only (no LLM).
Prereq: Qdrant up + mmwrag indexed (zorich_v1+v2+lebl).
Run: uv run --no-sync python notebooks/eval_pool_compare.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from qdrant_client import QdrantClient, models  # noqa: E402

from src.eval import evaluate, load_gold  # noqa: E402
from src.eval.metrics import reciprocal_rank  # noqa: E402
from src.index import BGEM3Embedder, IndexConfig, QdrantStore  # noqa: E402
from src.query import BGEReranker, HybridRetriever, RerankingRetriever  # noqa: E402
from src.query.schema import Source  # noqa: E402

FETCH_K = 50
cfg = IndexConfig.from_env_file()
client = QdrantClient(host=cfg.host, port=cfg.port, trust_env=False)
emb = BGEM3Embedder()
COLL = cfg.collection


def _flt(book_id):
    if not book_id:
        return None
    return models.Filter(must=[models.FieldCondition(
        key="book_id", match=models.MatchValue(value=book_id))])


def _sources(points):
    out = []
    for i, p in enumerate(points, start=1):
        pl = p.payload
        out.append(Source(n=i, book_id=pl["book_id"], chunk_index=pl["chunk_index"],
                          page_start=pl["page_start"], page_end=pl["page_end"],
                          heading_path=pl.get("heading_path", []), text=pl["text"],
                          score=float(p.score)))
    return out


class DenseOnly:
    """Dense-only candidate retriever: skips sparse entirely. Caches one BGE-M3
    embedding per question text (same pattern as diag_rerank_pool.py)."""

    def __init__(self):
        self._cache = {}

    def search(self, q, *, top_k, book_id=None):
        if q not in self._cache:
            self._cache[q] = emb.embed_texts([q], is_query=True)[0]
        e = self._cache[q]
        pts = client.query_points(COLL, query=e.dense, using="dense", limit=top_k,
                                  query_filter=_flt(book_id), with_payload=True).points
        return _sources(pts)


def _cat(i):
    return (i.note or "?").split()[0] if i.note else "?"


def _is_en(i):
    return bool(i.note and "EN" in i.note.split())


def _subset_preds(gold):
    """(label, predicate) over GoldItem; ALL + per category + RU/EN + per book."""
    preds = [("ALL", lambda i: True)]
    for c in sorted({_cat(i) for i in gold}):
        preds.append((f"cat={c}", lambda i, c=c: _cat(i) == c))
    preds.append(("RU", lambda i: not _is_en(i)))
    preds.append(("EN", _is_en))
    for b in sorted({i.book_id for i in gold}):
        preds.append((f"book={b}", lambda i, b=b: i.book_id == b))
    return preds


def _agg(results):
    """hit@{1,5,10} / MRR / miss over a list of QuestionResult."""
    n = len(results) or 1
    hits = {k: sum(r.hits[k] for r in results) / n for k in (1, 5, 10)}
    mrr = sum(reciprocal_rank(r.first_relevant_rank) for r in results) / n
    miss = sum(1 for r in results if r.first_relevant_rank is None)
    return hits, mrr, miss, len(results)


def main():
    gold = load_gold(ROOT / "eval" / "gold" / "corpus_v1.yaml")
    reranker = BGEReranker()  # shared
    configs = [
        ("base-hybrid", HybridRetriever(emb, QdrantStore(cfg))),
        ("base-dense", DenseOnly()),
        ("rerank-hybrid", RerankingRetriever(HybridRetriever(emb, QdrantStore(cfg)),
                                             reranker, fetch_k=FETCH_K)),
        ("rerank-dense", RerankingRetriever(DenseOnly(), reranker, fetch_k=FETCH_K)),
    ]
    print(f"corpus_v1: {len(gold)} questions, cross-book, fetch_k={FETCH_K}\n")

    # Run each config ONCE over the full gold; aggregate subsets locally from
    # per_question (avoids re-running the slow reranker per subset).
    reports = {name: evaluate(r, gold, filter_book=False).per_question
               for name, r in configs}

    for label, pred in _subset_preds(gold):
        keep = {i.id for i in gold if pred(i)}
        print(f"===== {label} ({len(keep)} q) =====")
        for name, _ in configs:
            rs = [q for q in reports[name] if q.item.id in keep]
            hits, mrr, miss, n = _agg(rs)
            print(f"  {name:14s} hit@1={hits[1]:.3f} hit@5={hits[5]:.3f} "
                  f"hit@10={hits[10]:.3f} MRR={mrr:.3f} miss={miss}/{n}")
        print()


if __name__ == "__main__":
    main()
