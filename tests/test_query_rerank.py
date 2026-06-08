# tests/test_query_rerank.py
import numpy as np

from src.query.rerank import BGEReranker, RerankingRetriever, maxsim
from src.query.schema import Source


def test_maxsim_sums_per_query_token_max():
    # q tokens are the two basis vectors; doc has both basis vectors + a diagonal one.
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    d = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    # row maxima over doc: max(1,0,0.5)=1 ; max(0,1,0.5)=1 -> sum 2.0
    assert maxsim(q, d) == 2.0


def test_maxsim_empty_returns_zero():
    assert maxsim(np.zeros((0, 2)), np.array([[1.0, 0.0]])) == 0.0
    assert maxsim(np.array([[1.0, 0.0]]), np.zeros((0, 2))) == 0.0


class FakeModel:
    """Stands in for FlagReranker.compute_score."""

    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def compute_score(self, pairs, normalize=False):
        self.calls.append(pairs)
        return self.scores


def test_bgereranker_builds_pairs_and_returns_floats():
    m = FakeModel([2.5, -1.0])
    r = BGEReranker(model=m)
    out = r.score("вопрос", ["a", "b"])
    assert out == [2.5, -1.0]
    assert m.calls == [[["вопрос", "a"], ["вопрос", "b"]]]


def test_bgereranker_single_score_wrapped_to_list():
    m = FakeModel(3.0)  # FlagReranker returns a scalar for a single pair
    r = BGEReranker(model=m)
    assert r.score("q", ["only"]) == [3.0]


def test_bgereranker_empty_passages_skips_model():
    m = FakeModel([1.0])
    r = BGEReranker(model=m)
    assert r.score("q", []) == []
    assert m.calls == []


def _src(n, text, page):
    return Source(n=n, book_id="b", chunk_index=n, page_start=page, page_end=page,
                  heading_path=[], text=text, score=0.0)


class FakeBase:
    def __init__(self, sources):
        self._sources = sources
        self.last_top_k = None
        self.last_book_id = "unset"

    def search(self, question, *, top_k, book_id=None):
        self.last_top_k = top_k
        self.last_book_id = book_id
        return self._sources


class FakeReranker:
    def __init__(self, scores):
        self._scores = scores
        self.called = False

    def score(self, query, passages):
        self.called = True
        return self._scores[:len(passages)]


def test_reranks_reorders_and_renumbers_and_truncates():
    base = FakeBase([_src(1, "a", 10), _src(2, "b", 20), _src(3, "c", 30)])
    rr = RerankingRetriever(base, FakeReranker([0.1, 0.9, 0.5]), fetch_k=30)
    out = rr.search("q", top_k=2)
    assert [s.text for s in out] == ["b", "c"]   # by score desc
    assert [s.n for s in out] == [1, 2]          # renumbered
    assert out[0].score == 0.9                   # reranker score replaces RRF score
    assert base.last_top_k == 30                 # fetch_k passed to base


def test_reranks_forwards_book_id():
    base = FakeBase([_src(1, "a", 10)])
    RerankingRetriever(base, FakeReranker([1.0])).search("q", top_k=5, book_id="zorich_v1")
    assert base.last_book_id == "zorich_v1"


def test_reranks_empty_candidates_skips_reranker():
    base = FakeBase([])
    rk = FakeReranker([1.0])
    out = RerankingRetriever(base, rk).search("q", top_k=5)
    assert out == []
    assert rk.called is False


from src.query import _maybe_rerank  # noqa: E402
from src.query.config import RerankConfig  # noqa: E402


def test_maybe_rerank_disabled_returns_base():
    base = FakeBase([])
    assert _maybe_rerank(base, RerankConfig(enabled=False)) is base


def test_maybe_rerank_enabled_wraps_base():
    base = FakeBase([])
    wrapped = _maybe_rerank(base, RerankConfig(enabled=True, device="cpu"))
    assert isinstance(wrapped, RerankingRetriever)
    assert wrapped._base is base


def test_maybe_rerank_threads_max_length():
    base = FakeBase([])
    wrapped = _maybe_rerank(base, RerankConfig(enabled=True, device="cpu", max_length=256))
    assert wrapped._reranker._max_length == 256


from src.query.rerank import ColBERTReranker  # noqa: E402


class FakeColbertEmbedder:
    """Maps text -> a preset token matrix; records max_length passed."""

    def __init__(self, mapping):
        self.mapping = mapping
        self.max_lengths = []

    def embed_colbert(self, texts, *, max_length=None):
        self.max_lengths.append(max_length)
        return [self.mapping[t] for t in texts]


def test_colbert_reranker_scores_by_maxsim():
    emb = FakeColbertEmbedder({
        "q": np.array([[1.0, 0.0]]),
        "a": np.array([[1.0, 0.0]]),   # maxsim with q = 1.0
        "b": np.array([[0.0, 1.0]]),   # maxsim with q = 0.0
    })
    r = ColBERTReranker(emb, max_length=512)
    assert r.score("q", ["a", "b"]) == [1.0, 0.0]


def test_colbert_reranker_empty_passages():
    emb = FakeColbertEmbedder({"q": np.array([[1.0, 0.0]])})
    r = ColBERTReranker(emb)
    assert r.score("q", []) == []


def test_colbert_reranker_passes_max_length():
    emb = FakeColbertEmbedder({"q": np.array([[1.0]]), "a": np.array([[1.0]])})
    ColBERTReranker(emb, max_length=256).score("q", ["a"])
    assert 256 in emb.max_lengths
