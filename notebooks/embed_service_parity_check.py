# notebooks/embed_service_parity_check.py
"""Parity check: local (in-process) vs. network (src.embed_service) BGE-M3
embedder + cross-encoder reranker must produce identical retrieval results
on the same gold questions -- this is a pure infra move, not a retrieval
experiment, so any divergence here is a bug in the HTTP round trip.
Prereqs: Qdrant up with the indexed corpus; src.embed_service.app running
(uv run --no-sync python -m src.embed_service.app); eval/gold/corpus_v1.yaml
present.
Run: uv run --no-sync python notebooks/embed_service_parity_check.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.embed_service.config import EmbedServiceConfig  # noqa: E402
from src.eval import evaluate, format_report, load_gold  # noqa: E402
from src.index import BGEM3Embedder, IndexConfig, NetworkEmbedder, QdrantStore  # noqa: E402
from src.query import BGEReranker, HybridRetriever, NetworkReranker, RerankingRetriever  # noqa: E402

GOLD_PATH = ROOT / "eval" / "gold" / "corpus_v1.yaml"
SUBSET_SIZE = 15  # keep the manual check quick; full corpus_v1 is 100 questions


def main() -> None:
    gold = load_gold(GOLD_PATH)[:SUBSET_SIZE]
    store_config = IndexConfig.from_env_file()
    esc = EmbedServiceConfig.from_env_file()

    store = QdrantStore(store_config)
    # device="cpu" on both local models: avoids a second GPU-resident copy
    # fighting the separately-running embed-service process for VRAM (running
    # two processes' models on the same small GPU concurrently has caused
    # segfaults in this project -- see "GPU concurrency" in DECISIONS.md) --
    # not a precision/determinism choice.
    local_base = HybridRetriever(BGEM3Embedder(device="cpu"), store)
    network_base = HybridRetriever(NetworkEmbedder(host=esc.host, port=esc.port), store)

    print("=== dense+sparse (no rerank) ===")
    print("local:  ", format_report(evaluate(local_base, gold, ks=(5, 10))))
    print("network:", format_report(evaluate(network_base, gold, ks=(5, 10))))

    local_reranked = RerankingRetriever(local_base, BGEReranker(device="cpu"), fetch_k=50)
    network_reranked = RerankingRetriever(
        network_base, NetworkReranker(host=esc.host, port=esc.port), fetch_k=50,
    )

    print("\n=== + reranker ===")
    print("local:  ", format_report(evaluate(local_reranked, gold, ks=(5, 10))))
    print("network:", format_report(evaluate(network_reranked, gold, ks=(5, 10))))


if __name__ == "__main__":
    main()
