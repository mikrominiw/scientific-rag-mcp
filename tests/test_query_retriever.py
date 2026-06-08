# tests/test_query_retriever.py
from src.index.schema import ChunkEmbedding
from src.index.store import Hit
from src.query.retriever import HybridRetriever
from src.query.schema import Source


class FakeEmbedder:
    def __init__(self):
        self.last_is_query = None
        self.last_texts = None

    def embed_texts(self, texts, *, is_query=False):
        self.last_is_query = is_query
        self.last_texts = list(texts)
        return [ChunkEmbedding(dense=[0.1] * 1024, sparse_indices=[1], sparse_values=[1.0])
                for _ in texts]


class FakeStore:
    def __init__(self, hits):
        self._hits = hits
        self.last_limit = None
        self.last_book_id = "unset"

    def search(self, query, *, limit, book_id=None):
        self.last_limit = limit
        self.last_book_id = book_id
        return self._hits


def _hit(idx, book="b"):
    return Hit(score=1.0 / (idx + 1), payload={
        "text": f"text {idx}", "book_id": book, "chunk_index": idx,
        "page_start": idx + 1, "page_end": idx + 1, "heading_path": ["H"],
    })


def test_embeds_question_as_query():
    emb = FakeEmbedder()
    r = HybridRetriever(emb, FakeStore([_hit(0)]))
    r.search("вопрос?", top_k=5)
    assert emb.last_is_query is True
    assert emb.last_texts == ["вопрос?"]


def test_passes_limit_and_book_id_to_store():
    store = FakeStore([_hit(0)])
    HybridRetriever(FakeEmbedder(), store).search("q", top_k=7, book_id="zorich")
    assert store.last_limit == 7
    assert store.last_book_id == "zorich"


def test_maps_hits_to_numbered_sources():
    store = FakeStore([_hit(0), _hit(1)])
    sources = HybridRetriever(FakeEmbedder(), store).search("q", top_k=10)
    assert all(isinstance(s, Source) for s in sources)
    assert [s.n for s in sources] == [1, 2]
    assert sources[0].text == "text 0"
    assert sources[1].page_start == 2
    assert sources[0].score == 1.0


def test_empty_hits_yields_empty_sources():
    sources = HybridRetriever(FakeEmbedder(), FakeStore([])).search("q", top_k=5)
    assert sources == []
