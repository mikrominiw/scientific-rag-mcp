# notebooks/eval_onelang.py
"""Genuine cross-lingual need: concepts present in ONE language only (no same-language
fallback). Runs cross-book (filter_book=False) and reports per cell. The EN->RU cells
are the genuine cross-lingual need (English question, Russian-only answer); RU->RU are
same-language controls. Retrieval only (no LLM).
Prereq: Qdrant up with zorich_v1 + zorich_v2 + lebl indexed; onelang_v1.yaml authored.
Run: uv run --no-sync python notebooks/eval_onelang.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.eval import cell_report, evaluate, load_onelang_gold  # noqa: E402
from src.index import BGEM3Embedder, IndexConfig, QdrantStore  # noqa: E402
from src.query import BGEReranker, HybridRetriever, RerankingRetriever  # noqa: E402

FETCH_K = 50


def main():
    gold = load_onelang_gold(ROOT / "eval" / "gold" / "onelang_v1.yaml")
    base = HybridRetriever(BGEM3Embedder(), QdrantStore(IndexConfig.from_env_file()))
    reranked = RerankingRetriever(base, BGEReranker(), fetch_k=FETCH_K)

    print("===== BASE (hybrid) =====")
    print(cell_report(evaluate(base, gold, filter_book=False)))
    print("\n===== RERANKED =====")
    print(cell_report(evaluate(reranked, gold, filter_book=False)))


if __name__ == "__main__":
    main()
