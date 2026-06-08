# tests/test_query_llm.py
from types import SimpleNamespace

import pytest

from src.query.llm import OpenAICompatibleClient


class _Completions:
    def __init__(self, resp):
        self._resp = resp
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self._resp


class _FakeClient:
    def __init__(self, resp):
        self.chat = SimpleNamespace(completions=_Completions(resp))


def _client_with(resp):
    return OpenAICompatibleClient(api_key="x", model="m", client=_FakeClient(resp))


def _ok(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_complete_returns_message_content():
    assert _client_with(_ok("hello")).complete(system="s", user="u") == "hello"


def test_complete_none_content_becomes_empty_string():
    assert _client_with(_ok(None)).complete(system="s", user="u") == ""


def test_complete_raises_clear_error_when_no_choices():
    # OpenRouter can return an error-shaped body (HTTP 200, choices=None) when the
    # upstream model fails / rate-limits. We must surface that, not crash on [0].
    resp = SimpleNamespace(choices=None, error={"message": "rate limited", "code": 429})
    with pytest.raises(RuntimeError, match="rate limited"):
        _client_with(resp).complete(system="s", user="u")


def test_complete_sends_response_format_only_with_schema():
    c = _client_with(_ok("x"))
    completions = c._client.chat.completions
    c.complete(system="s", user="u")
    assert "response_format" not in completions.kwargs
    c.complete(system="s", user="u", json_schema={"name": "z", "schema": {}})
    assert completions.kwargs["response_format"]["type"] == "json_schema"
