# notebooks/eval_colbert_compare.py
"""Compare reranking backends head-to-head: base (no rerank) vs cross-encoder vs
ColBERT (BGE-M3 late-interaction MaxSim), over the SAME hybrid pool, CROSS-BOOK.
Runs on corpus_v1 (subset slices) and crosslingual_v1 (cells). Retrieval only.
Shared BGE-M3 instance (dense pool + colbert) to fit 6 GB VRAM.
Prereq: Qdrant up + mmwrag indexed. Run: uv run --no-sync python notebooks/eval_colbert_compare.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.eval import evaluate, load_gold  # noqa: E402
from src.eval.gold import load_crosslingual_gold  # noqa: E402
from src.eval.metrics import reciprocal_rank  # noqa: E402
from src.eval.runner import cell_report  # noqa: E402
from src.index import BGEM3Embedder, IndexConfig, QdrantStore  # noqa: E402
from src.query import (  # noqa: E402
    BGEReranker,
    ColBERTReranker,
    HybridRetriever,
    RerankingRetriever,
)

FETCH_K = 50
cfg = IndexConfig.from_env_file()
emb = BGEM3Embedder()                     # shared: dense pool AND colbert reranker
pool = HybridRetriever(emb, QdrantStore(cfg))
cross = BGEReranker(max_length=512)
colbert = ColBERTReranker(emb, max_length=512)

CONFIGS = [
    ("base", pool),
    ("rerank-cross", RerankingRetriever(pool, cross, fetch_k=FETCH_K)),
    ("rerank-colbert", RerankingRetriever(pool, colbert, fetch_k=FETCH_K)),
]


def _cat(i):
    return (i.note or "?").split()[0] if i.note else "?"


def _is_en(i):
    return bool(i.note and "EN" in i.note.split())


def _subset_preds(gold):
    preds = [("ALL", lambda i: True)]
    for c in sorted({_cat(i) for i in gold}):
        preds.append((f"cat={c}", lambda i, c=c: _cat(i) == c))
    preds.append(("RU", lambda i: not _is_en(i)))
    preds.append(("EN", _is_en))
    for b in sorted({i.book_id for i in gold}):
        preds.append((f"book={b}", lambda i, b=b: i.book_id == b))
    return preds


def _agg(results):
    n = len(results) or 1
    hits = {k: sum(r.hits[k] for r in results) / n for k in (1, 5, 10)}
    mrr = sum(reciprocal_rank(r.first_relevant_rank) for r in results) / n
    miss = sum(1 for r in results if r.first_relevant_rank is None)
    return hits, mrr, miss, len(results)


def run_corpus():
    gold = load_gold(ROOT / "eval" / "gold" / "corpus_v1.yaml")
    print(f"\n##### corpus_v1: {len(gold)} q, cross-book, fetch_k={FETCH_K} #####")
    reports = {name: evaluate(r, gold, filter_book=False).per_question
               for name, r in CONFIGS}
    for label, pred in _subset_preds(gold):
        keep = {i.id for i in gold if pred(i)}
        print(f"===== {label} ({len(keep)} q) =====")
        for name, _ in CONFIGS:
            rs = [q for q in reports[name] if q.item.id in keep]
            hits, mrr, miss, n = _agg(rs)
            print(f"  {name:15s} hit@1={hits[1]:.3f} hit@5={hits[5]:.3f} "
                  f"hit@10={hits[10]:.3f} MRR={mrr:.3f} miss={miss}/{n}")
        print()


def run_crosslingual():
    gold = load_crosslingual_gold(ROOT / "eval" / "gold" / "crosslingual_v1.yaml")
    print(f"\n##### crosslingual_v1: {len(gold)} units ({len(gold)//4} concepts), cross-book #####")
    for name, r in CONFIGS:
        print(f"----- {name} -----")
        print(cell_report(evaluate(r, gold, filter_book=False)))
        print()


def main():
    run_corpus()
    run_crosslingual()


if __name__ == "__main__":
    main()
