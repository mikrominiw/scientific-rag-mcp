# tests/test_index_embedder.py
from src.index.embedder import Embedder, lexical_weights_to_sparse
from src.index.schema import ChunkEmbedding


def test_lexical_weights_to_sparse_basic():
    idx, val = lexical_weights_to_sparse({"5": 0.9, "10": 0.1})
    assert idx == [5, 10]
    assert val == [0.9, 0.1]


def test_lexical_weights_to_sparse_drops_zeros():
    idx, val = lexical_weights_to_sparse({"5": 0.0, "10": 0.3})
    assert idx == [10]
    assert val == [0.3]


class _Fake(Embedder):
    def embed_texts(self, texts, *, is_query=False):
        return [ChunkEmbedding(dense=[float(len(t))], sparse_indices=[0], sparse_values=[1.0])
                for t in texts]


def test_embedder_subclass_usable():
    out = _Fake().embed_texts(["ab", "abc"])
    assert [e.dense[0] for e in out] == [2.0, 3.0]


def test_embedder_abc_embed_colbert_default_raises():
    from src.index.embedder import Embedder

    class Bare(Embedder):
        def embed_texts(self, texts, *, is_query=False):
            return []

    import pytest
    with pytest.raises(NotImplementedError):
        Bare().embed_colbert(["x"])
