# notebooks/sweep_rerank.py
"""Sweep reranker knobs (fetch_k x max_length) on the eval gold set (ALL/RU/EN).
Measures retrieval only (no LLM). Prereq: Qdrant up + indexed zorich_v1, gold authored.
Downloads bge-reranker-v2-m3 weights (~2.3 GB) on first run.
Run: uv run --no-sync python notebooks/sweep_rerank.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.eval import evaluate, load_gold  # noqa: E402
from src.index import BGEM3Embedder, IndexConfig, QdrantStore  # noqa: E402
from src.query import BGEReranker, HybridRetriever, RerankingRetriever  # noqa: E402

BOOK = "zorich_v1"
FETCH_KS = [30, 50]
MAX_LENGTHS = [512, 1024]


def _row(name, gold, r):
    rep = evaluate(r, gold)
    miss = sum(1 for q in rep.per_question if q.first_relevant_rank is None)
    return (f"{name:18s} hit@1={rep.hit_at_k[1]:.3f} hit@5={rep.hit_at_k[5]:.3f} "
            f"hit@10={rep.hit_at_k[10]:.3f} MRR={rep.mrr:.3f} miss={miss}/{len(gold)}")


def main():
    gold = load_gold(ROOT / "eval" / "gold" / f"{BOOK}.yaml")
    en = [g for g in gold if g.note and g.note.startswith("EN")]
    ru = [g for g in gold if not (g.note and g.note.startswith("EN"))]
    subsets = [("ALL", gold), ("RU", ru), ("EN", en)]

    base = HybridRetriever(BGEM3Embedder(), QdrantStore(IndexConfig.from_env_file()))

    for ml in MAX_LENGTHS:                      # one weight load per max_length
        reranker = BGEReranker(max_length=ml)
        for fk in FETCH_KS:
            r = RerankingRetriever(base, reranker, fetch_k=fk)
            print(f"\n===== fetch_k={fk}, max_length={ml} =====")
            for title, subset in subsets:
                print(_row(title, subset, r))


if __name__ == "__main__":
    main()
