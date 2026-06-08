# notebooks/diag_crosslingual.py
"""Diagnose WHY the RU->EN cross-lingual cell is ~0. Separate three causes with a
2x2 (pool x scope) on crosslingual_v1 cells, base pool only (reranker can't fix a
pool miss):
  - pool:  hybrid (dense+sparse)  vs  dense-only (sparse off)
  - scope: cross-book (filter_book=False, RU equivalents compete)
           vs target-filtered (filter_book=True, only the target book)

Read (focus RU->EN):
  dense/cross-book >> hybrid/cross-book   -> sparse drag      (a) -> script-aware fusion helps
  hybrid/target    >> hybrid/cross-book   -> crowding         (b) -> agent layer, not fusion
  dense/target     still ~0               -> dense ceiling    (c) -> query translation needed

Retrieval only, no LLM. Prereq: Qdrant up + mmwrag indexed.
Run: uv run --no-sync python notebooks/diag_crosslingual.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from qdrant_client import QdrantClient, models  # noqa: E402

from src.eval import evaluate  # noqa: E402
from src.eval.gold import load_crosslingual_gold  # noqa: E402
from src.eval.runner import cell_report  # noqa: E402
from src.index import BGEM3Embedder, IndexConfig, QdrantStore  # noqa: E402
from src.query import HybridRetriever  # noqa: E402
from src.query.schema import Source  # noqa: E402

cfg = IndexConfig.from_env_file()
client = QdrantClient(host=cfg.host, port=cfg.port, trust_env=False)
emb = BGEM3Embedder()
COLL = cfg.collection
pool = HybridRetriever(emb, QdrantStore(cfg))


def _flt(book_id):
    if not book_id:
        return None
    return models.Filter(must=[models.FieldCondition(
        key="book_id", match=models.MatchValue(value=book_id))])


class DenseOnly:
    """Dense-only candidate retriever: skips sparse entirely."""

    def __init__(self):
        self._cache = {}

    def search(self, q, *, top_k, book_id=None):
        if q not in self._cache:
            self._cache[q] = emb.embed_texts([q], is_query=True)[0]
        e = self._cache[q]
        pts = client.query_points(COLL, query=e.dense, using="dense", limit=top_k,
                                  query_filter=_flt(book_id), with_payload=True).points
        out = []
        for i, p in enumerate(pts, start=1):
            pl = p.payload
            out.append(Source(n=i, book_id=pl["book_id"], chunk_index=pl["chunk_index"],
                              page_start=pl["page_start"], page_end=pl["page_end"],
                              heading_path=pl.get("heading_path", []), text=pl["text"],
                              score=float(p.score)))
        return out


dense = DenseOnly()

CONFIGS = [
    ("hybrid / cross-book", pool, False),
    ("hybrid / target-filtered", pool, True),
    ("dense  / cross-book", dense, False),
    ("dense  / target-filtered", dense, True),
]


def main():
    gold = load_crosslingual_gold(ROOT / "eval" / "gold" / "crosslingual_v1.yaml")
    print(f"crosslingual_v1: {len(gold)} units ({len(gold)//4} concepts)\n")
    for name, r, fb in CONFIGS:
        print(f"===== {name}  (filter_book={fb}) =====")
        print(cell_report(evaluate(r, gold, filter_book=fb)))
        print()


if __name__ == "__main__":
    main()
