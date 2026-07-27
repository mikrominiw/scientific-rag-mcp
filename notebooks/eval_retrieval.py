# notebooks/eval_retrieval.py
"""Manual end-to-end retrieval eval against the real index.

Prereq: Qdrant up (docker) with one book indexed, and eval/gold/<BOOK>.yaml
authored. Measures retrieval only — the LLM is never called.
Run: uv run --no-sync python notebooks/eval_retrieval.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.eval import evaluate, format_report, load_gold  # noqa: E402
from src.index import BGEM3Embedder, IndexConfig, QdrantStore  # noqa: E402
from src.query import HybridRetriever  # noqa: E402

BOOK = "zorich_v1"


def main() -> None:
    gold = load_gold(ROOT / "eval" / "gold" / f"{BOOK}.yaml")
    retriever = HybridRetriever(BGEM3Embedder(), QdrantStore(IndexConfig.from_env_file()))
    report = evaluate(retriever, gold)
    print(format_report(report))


if __name__ == "__main__":
    main()
