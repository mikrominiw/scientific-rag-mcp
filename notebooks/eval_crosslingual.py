# notebooks/eval_crosslingual.py
"""Cross-lingual retrieval eval per cell (question-lang x target-book).
Loads concept gold, runs cross-book (filter_book=False), prints a 4-cell table
for baseline and reranked. Retrieval only (no LLM).
Prereq: Qdrant up with zorich_v1 + zorich_v2 + lebl indexed; crosslingual_v1.yaml authored.
Run: uv run --no-sync python notebooks/eval_crosslingual.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.eval import cell_report, evaluate, load_crosslingual_gold  # noqa: E402
from src.index import BGEM3Embedder, IndexConfig, QdrantStore  # noqa: E402
from src.query import BGEReranker, HybridRetriever, RerankingRetriever  # noqa: E402

FETCH_K = 50


def main():
    gold = load_crosslingual_gold(ROOT / "eval" / "gold" / "crosslingual_v1.yaml")
    base = HybridRetriever(BGEM3Embedder(), QdrantStore(IndexConfig.from_env_file()))
    reranked = RerankingRetriever(base, BGEReranker(), fetch_k=FETCH_K)

    print("===== BASE (hybrid) =====")
    print(cell_report(evaluate(base, gold, filter_book=False)))
    print("\n===== RERANKED =====")
    print(cell_report(evaluate(reranked, gold, filter_book=False)))


if __name__ == "__main__":
    main()
