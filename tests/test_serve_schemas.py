import pytest
from pydantic import ValidationError


def test_answer_request_defaults():
    from src.serve.schemas import AnswerRequest

    req = AnswerRequest(question="q")
    assert req.book_id is None
    assert req.top_k is None


def test_answer_request_accepts_optional_fields():
    from src.serve.schemas import AnswerRequest

    req = AnswerRequest(question="q", book_id="lebl", top_k=5)
    assert req.book_id == "lebl"
    assert req.top_k == 5


def test_answer_request_rejects_missing_question():
    from src.serve.schemas import AnswerRequest

    with pytest.raises(ValidationError):
        AnswerRequest()
