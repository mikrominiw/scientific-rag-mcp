# tests/test_index_schema.py
from src.index.schema import ChunkEmbedding


def test_chunk_embedding_fields():
    e = ChunkEmbedding(dense=[0.1, 0.2], sparse_indices=[5], sparse_values=[0.9])
    assert e.dense == [0.1, 0.2]
    assert e.sparse_indices == [5]
    assert e.sparse_values == [0.9]
