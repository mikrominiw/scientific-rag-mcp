# tests/test_index_gpu_lock.py
import time
from concurrent.futures import ThreadPoolExecutor

from src.index.embedder import BGEM3Embedder
from src.query.rerank import BGEReranker


def test_embedder_and_reranker_forward_passes_are_mutually_serialized(monkeypatch):
    """Regression guard: per-instance locks on BGEM3Embedder and BGEReranker
    each stop concurrent calls to *themselves*, but a thread running
    embedder.embed_texts() could still overlap a different thread running
    reranker.score() -- two different GPU model instances hitting the same
    6GB card at once, observed to segfault the process running
    notebooks/observability_report.py under a ThreadPoolExecutor. The shared
    GPU_LOCK in src/index/gpu_lock.py must serialize both together."""
    in_flight = []
    max_concurrent = []

    def _mark():
        in_flight.append(1)
        max_concurrent.append(len(in_flight))
        time.sleep(0.05)  # widen the race window
        in_flight.pop()

    class _FakeEmbedModel:
        def encode(self, texts, **kwargs):
            _mark()
            return {"dense_vecs": [[0.0] for _ in texts], "lexical_weights": [{} for _ in texts]}

    class _FakeScoreModel:
        def compute_score(self, pairs, normalize=False):
            _mark()
            return [0.0 for _ in pairs]

    embedder = BGEM3Embedder(device="cpu")
    embedder._model = _FakeEmbedModel()
    reranker = BGEReranker(model=_FakeScoreModel())

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(embedder.embed_texts, ["x"]) for _ in range(2)]
        futures += [pool.submit(reranker.score, "q", ["a"]) for _ in range(2)]
        for f in futures:
            f.result()

    assert max(max_concurrent) == 1
