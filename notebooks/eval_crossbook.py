# notebooks/eval_crossbook.py
"""Cross-book retrieval eval: zorich_v1 gold against a multi-book index (v1 + v2).
Compares single-book (filter_book=True) vs cross-book (filter_book=False), baseline
vs reranked, ALL/RU/EN. Measures retrieval only (no LLM).
Prereq: Qdrant up with BOTH zorich_v1 and zorich_v2 indexed.
Run: uv run --no-sync python notebooks/eval_crossbook.py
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
FETCH_K = 50  # shipped default


def _row(name, gold, r, filter_book):
    rep = evaluate(r, gold, filter_book=filter_book)
    miss = sum(1 for q in rep.per_question if q.first_relevant_rank is None)
    return (f"{name:16s} hit@1={rep.hit_at_k[1]:.3f} hit@5={rep.hit_at_k[5]:.3f} "
            f"hit@10={rep.hit_at_k[10]:.3f} MRR={rep.mrr:.3f} miss={miss}/{len(gold)}")


def main():
    gold = load_gold(ROOT / "eval" / "gold" / f"{BOOK}.yaml")
    en = [g for g in gold if g.note and g.note.startswith("EN")]
    ru = [g for g in gold if not (g.note and g.note.startswith("EN"))]
    subsets = [("ALL", gold), ("RU", ru), ("EN", en)]

    base = HybridRetriever(BGEM3Embedder(), QdrantStore(IndexConfig.from_env_file()))
    reranked = RerankingRetriever(base, BGEReranker(), fetch_k=FETCH_K)

    for title, subset in subsets:
        print(f"\n===== {title} ({len(subset)} q) =====")
        print(_row("base single", subset, base, True))
        print(_row("base cross", subset, base, False))
        print(_row("rerank single", subset, reranked, True))
        print(_row("rerank cross", subset, reranked, False))


if __name__ == "__main__":
    main()
