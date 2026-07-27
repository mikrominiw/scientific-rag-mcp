# tests/test_gigachat_auth.py
import httpx
import pytest

from src.query.gigachat_auth import GigaChatTokenProvider


class _FakeResponse:
    def __init__(self, *, status_code=200, body=None):
        self.status_code = status_code
        self._body = body or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            request = httpx.Request("POST", "https://example.test")
            raise httpx.HTTPStatusError(
                "error", request=request,
                response=httpx.Response(self.status_code, request=request),
            )

    def json(self):
        return self._body


def test_missing_auth_key_raises():
    with pytest.raises(RuntimeError, match="GIGACHAT_AUTH_KEY"):
        GigaChatTokenProvider(auth_key="")


def test_get_token_exchanges_auth_key_for_access_token(monkeypatch):
    calls = []

    def fake_post(url, *, headers, data, verify, timeout):
        calls.append({"url": url, "headers": headers, "data": data, "verify": verify})
        return _FakeResponse(body={"access_token": "tok-1", "expires_at": 99999999999999})

    monkeypatch.setattr("httpx.post", fake_post)

    provider = GigaChatTokenProvider(auth_key="YWJj", scope="GIGACHAT_API_PERS")
    token = provider.get_token()

    assert token == "tok-1"
    assert len(calls) == 1
    assert calls[0]["headers"]["Authorization"] == "Basic YWJj"
    assert calls[0]["data"] == {"scope": "GIGACHAT_API_PERS"}
    assert calls[0]["verify"] is True


def test_get_token_caches_until_expiry(monkeypatch):
    calls = {"n": 0}

    def fake_post(url, **kwargs):
        calls["n"] += 1
        return _FakeResponse(body={"access_token": f"tok-{calls['n']}", "expires_at": 99999999999999})

    monkeypatch.setattr("httpx.post", fake_post)

    provider = GigaChatTokenProvider(auth_key="k")
    first = provider.get_token()
    second = provider.get_token()

    assert first == second == "tok-1"
    assert calls["n"] == 1


def test_get_token_refreshes_after_expiry(monkeypatch):
    calls = {"n": 0}

    def fake_post(url, **kwargs):
        calls["n"] += 1
        # expires_at in the past -> immediately stale
        return _FakeResponse(body={"access_token": f"tok-{calls['n']}", "expires_at": 1})

    monkeypatch.setattr("httpx.post", fake_post)

    provider = GigaChatTokenProvider(auth_key="k")
    first = provider.get_token()
    second = provider.get_token()

    assert first == "tok-1"
    assert second == "tok-2"
    assert calls["n"] == 2


def test_get_token_without_expires_at_uses_fallback_lifetime(monkeypatch):
    def fake_post(url, **kwargs):
        return _FakeResponse(body={"access_token": "tok"})

    monkeypatch.setattr("httpx.post", fake_post)

    provider = GigaChatTokenProvider(auth_key="k")
    token = provider.get_token()

    assert token == "tok"
    assert provider._expires_at > 0


def test_get_token_propagates_http_error(monkeypatch):
    def fake_post(url, **kwargs):
        return _FakeResponse(status_code=401)

    monkeypatch.setattr("httpx.post", fake_post)

    provider = GigaChatTokenProvider(auth_key="k")
    with pytest.raises(httpx.HTTPStatusError):
        provider.get_token()


def test_verify_ssl_false_passed_through(monkeypatch):
    captured = {}

    def fake_post(url, *, headers, data, verify, timeout):
        captured["verify"] = verify
        return _FakeResponse(body={"access_token": "tok"})

    monkeypatch.setattr("httpx.post", fake_post)

    GigaChatTokenProvider(auth_key="k", verify_ssl=False).get_token()

    assert captured["verify"] is False
