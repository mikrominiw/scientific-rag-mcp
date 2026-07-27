import pytest
from pydantic import ValidationError


def test_embed_request_defaults():
    from src.embed_service.schemas import EmbedRequest

    req = EmbedRequest(texts=["a", "b"])
    assert req.is_query is False


def test_embed_request_rejects_missing_texts():
    from src.embed_service.schemas import EmbedRequest

    with pytest.raises(ValidationError):
        EmbedRequest()


def test_embed_response_item_roundtrip():
    from src.embed_service.schemas import EmbedResponse, EmbedResponseItem

    resp = EmbedResponse(embeddings=[
        EmbedResponseItem(dense=[0.1, 0.2], sparse_indices=[1], sparse_values=[0.5]),
    ])
    assert resp.embeddings[0].dense == [0.1, 0.2]


def test_rerank_request_and_response():
    from src.embed_service.schemas import RerankRequest, RerankResponse

    req = RerankRequest(query="q", passages=["a", "b"])
    assert req.passages == ["a", "b"]
    resp = RerankResponse(scores=[1.0, 2.0])
    assert resp.scores == [1.0, 2.0]
