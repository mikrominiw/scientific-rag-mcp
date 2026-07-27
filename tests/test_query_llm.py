# tests/test_query_llm.py
from types import SimpleNamespace

import httpx
import pytest

from src.query.config import LLMReliabilityConfig, QueryConfig
from src.query.llm import (
    LLMClient,
    OpenAICompatibleClient,
    RetryingLLMClient,
    default_llm_client,
    llm_client_from_config,
)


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


def test_complete_json_object_mode_sends_type_only():
    c = OpenAICompatibleClient(api_key="x", model="m", client=_FakeClient(_ok("x")),
                                structured_output="json_object")
    completions = c._client.chat.completions
    c.complete(system="s", user="u", json_schema={"name": "z", "schema": {}})
    assert completions.kwargs["response_format"] == {"type": "json_object"}


def test_complete_none_mode_omits_response_format_even_with_schema():
    c = OpenAICompatibleClient(api_key="x", model="m", client=_FakeClient(_ok("x")),
                                structured_output="none")
    completions = c._client.chat.completions
    c.complete(system="s", user="u", json_schema={"name": "z", "schema": {}})
    assert "response_format" not in completions.kwargs


def test_invalid_structured_output_raises():
    with pytest.raises(ValueError, match="structured_output"):
        OpenAICompatibleClient(api_key="x", model="m", structured_output="bogus")


def test_complete_passes_timeout_and_max_retries_to_openai_client(monkeypatch):
    captured = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = SimpleNamespace(completions=_Completions(_ok("hi")))

    monkeypatch.setattr("openai.OpenAI", _FakeOpenAI)

    c = OpenAICompatibleClient(api_key="k", model="m", timeout=42.0)
    c.complete(system="s", user="u")

    assert captured["timeout"] == 42.0
    assert captured["max_retries"] == 0


def test_complete_without_timeout_omits_it_from_openai_client(monkeypatch):
    captured = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = SimpleNamespace(completions=_Completions(_ok("hi")))

    monkeypatch.setattr("openai.OpenAI", _FakeOpenAI)

    c = OpenAICompatibleClient(api_key="k", model="m")
    c.complete(system="s", user="u")

    assert "timeout" not in captured
    assert captured["max_retries"] == 0


def test_complete_with_verify_ssl_false_passes_httpx_client(monkeypatch):
    captured = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = SimpleNamespace(completions=_Completions(_ok("hi")))

    monkeypatch.setattr("openai.OpenAI", _FakeOpenAI)

    c = OpenAICompatibleClient(api_key="k", model="m", verify_ssl=False)
    c.complete(system="s", user="u")

    assert isinstance(captured["http_client"], httpx.Client)


def test_complete_with_verify_ssl_true_omits_http_client(monkeypatch):
    captured = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = SimpleNamespace(completions=_Completions(_ok("hi")))

    monkeypatch.setattr("openai.OpenAI", _FakeOpenAI)

    c = OpenAICompatibleClient(api_key="k", model="m")
    c.complete(system="s", user="u")

    assert "http_client" not in captured


class _FailNTimesThenSucceed(LLMClient):
    """Fake LLMClient: raises the given exception factory `fail_times` times,
    then returns "ok". Records sleep-free call count for assertions."""

    def __init__(self, exc_factory, fail_times: int):
        self._exc_factory = exc_factory
        self._fail_times = fail_times
        self.calls = 0

    def complete(self, **kwargs) -> str:
        self.calls += 1
        if self.calls <= self._fail_times:
            raise self._exc_factory()
        return "ok"


def _make_connection_error():
    from openai import APIConnectionError
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    return APIConnectionError(request=request)


def _make_rate_limit_error():
    from openai import RateLimitError
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    response = httpx.Response(429, request=request)
    return RateLimitError("rate limited", response=response, body=None)


def _make_internal_server_error():
    from openai import InternalServerError
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    response = httpx.Response(500, request=request)
    return InternalServerError("server error", response=response, body=None)


@pytest.mark.parametrize("exc_factory", [
    lambda: RuntimeError("LLM returned no choices"),
    _make_connection_error,
    _make_rate_limit_error,
    _make_internal_server_error,
])
def test_retrying_client_retries_transient_errors_then_succeeds(monkeypatch, exc_factory):
    monkeypatch.setattr("time.sleep", lambda s: None)
    inner = _FailNTimesThenSucceed(exc_factory, fail_times=2)
    client = RetryingLLMClient(inner, attempts=5, base_delay_s=1.0)

    result = client.complete(system="s", user="u")

    assert result == "ok"
    assert inner.calls == 3


def test_retrying_client_raises_after_exhausting_attempts(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    inner = _FailNTimesThenSucceed(_make_rate_limit_error, fail_times=10)
    client = RetryingLLMClient(inner, attempts=3, base_delay_s=1.0)

    with pytest.raises(Exception):  # RateLimitError
        client.complete(system="s", user="u")

    assert inner.calls == 3


def test_retrying_client_does_not_retry_non_transient_errors(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    inner = _FailNTimesThenSucceed(lambda: ValueError("bad request"), fail_times=10)
    client = RetryingLLMClient(inner, attempts=5, base_delay_s=1.0)

    with pytest.raises(ValueError):
        client.complete(system="s", user="u")

    assert inner.calls == 1


def test_retrying_client_backs_off_exponentially(monkeypatch):
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    inner = _FailNTimesThenSucceed(_make_rate_limit_error, fail_times=3)
    client = RetryingLLMClient(inner, attempts=5, base_delay_s=2.0)

    client.complete(system="s", user="u")

    assert sleeps == [2.0, 4.0, 8.0]


def test_retrying_client_logs_retry_attempts_via_observability(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    logged = []
    monkeypatch.setattr(
        "src.query.llm.log_retry_attempt",
        lambda exc, *, attempt, max_attempts: logged.append((attempt, max_attempts, str(exc))),
    )
    inner = _FailNTimesThenSucceed(_make_rate_limit_error, fail_times=2)
    client = RetryingLLMClient(inner, attempts=5, base_delay_s=1.0)

    client.complete(system="s", user="u")

    assert logged == [(1, 5, "rate limited"), (2, 5, "rate limited")]


def test_default_llm_client_returns_retrying_wrapper_around_openai_client():
    client = default_llm_client(
        api_key="k", model="m", base_url="https://example.test/v1",
        reliability=LLMReliabilityConfig(timeout_s=7.0, retry_attempts=2, retry_base_delay_s=1.0),
    )

    assert isinstance(client, RetryingLLMClient)
    assert isinstance(client._inner, OpenAICompatibleClient)


def test_default_llm_client_uses_explicit_reliability_config():
    reliability = LLMReliabilityConfig(timeout_s=7.0, retry_attempts=2, retry_base_delay_s=1.0)

    client = default_llm_client(api_key="k", model="m", base_url="https://example.test/v1",
                                 reliability=reliability)

    assert client._attempts == 2
    assert client._base_delay_s == 1.0
    assert client._inner._timeout == 7.0


def test_default_llm_client_falls_back_to_reliability_config_from_env(monkeypatch):
    sentinel = LLMReliabilityConfig(timeout_s=99.0, retry_attempts=9, retry_base_delay_s=3.0)
    monkeypatch.setattr(LLMReliabilityConfig, "from_env_file", classmethod(lambda cls, path=None: sentinel))

    client = default_llm_client(api_key="k", model="m", base_url="https://example.test/v1")

    assert client._attempts == 9
    assert client._base_delay_s == 3.0
    assert client._inner._timeout == 99.0


def test_complete_with_api_key_provider_fetches_key_on_first_build(monkeypatch):
    captured = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = SimpleNamespace(completions=_Completions(_ok("hi")))

    monkeypatch.setattr("openai.OpenAI", _FakeOpenAI)

    c = OpenAICompatibleClient(model="m", api_key_provider=lambda: "fresh-token")
    c.complete(system="s", user="u")

    assert captured["api_key"] == "fresh-token"


def test_complete_with_api_key_provider_refreshes_on_every_call():
    calls = {"n": 0}

    def provider():
        calls["n"] += 1
        return f"token-{calls['n']}"

    fake_client = _FakeClient(_ok("hi"))
    c = OpenAICompatibleClient(api_key="unused", model="m", client=fake_client,
                                api_key_provider=provider)

    c.complete(system="s", user="u")
    c.complete(system="s", user="u")

    assert calls["n"] == 2
    assert fake_client.api_key == "token-2"


def test_complete_without_api_key_provider_or_api_key_raises(monkeypatch):
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: SimpleNamespace())
    c = OpenAICompatibleClient(model="m")
    with pytest.raises(RuntimeError, match="No LLM API key"):
        c.complete(system="s", user="u")


def test_llm_client_from_config_openrouter_uses_static_api_key(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "src.query.llm.default_llm_client",
        lambda **kwargs: captured.update(kwargs) or "sentinel",
    )
    config = QueryConfig(provider="openrouter", api_key="k", model="m", base_url="u")

    result = llm_client_from_config(config)

    assert result == "sentinel"
    assert captured["api_key"] == "k"
    assert captured["model"] == "m"
    assert captured["base_url"] == "u"
    assert "api_key_provider" not in captured


def test_complete_uses_default_openai_factory_when_tracing_disabled(monkeypatch):
    from src.observability import tracing as observability_tracing
    observability_tracing.init_tracing()  # ensure disabled (repo .env default)

    captured = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            captured["via"] = "default"
            self.chat = SimpleNamespace(completions=_Completions(_ok("hi")))

    monkeypatch.setattr("openai.OpenAI", _FakeOpenAI)

    c = OpenAICompatibleClient(api_key="k", model="m")
    c.complete(system="s", user="u")

    assert captured["via"] == "default"


def test_complete_uses_langfuse_openai_factory_when_tracing_enabled(monkeypatch):
    from src.observability import tracing as observability_tracing
    from src.observability.config import TracingConfig
    observability_tracing.init_tracing(TracingConfig(enabled=True))

    class _FakeLangfuseOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=_Completions(_ok("hi")))

    monkeypatch.setattr("langfuse.openai.OpenAI", _FakeLangfuseOpenAI, raising=False)

    try:
        c = OpenAICompatibleClient(api_key="k", model="m")
        result = c.complete(system="s", user="u")
    finally:
        observability_tracing.init_tracing(TracingConfig(enabled=False))  # reset for later tests

    assert result == "hi"


def test_openai_factory_override_bypasses_tracing_check():
    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=_Completions(_ok("explicit")))

    c = OpenAICompatibleClient(api_key="k", model="m", openai_factory=lambda: _FakeOpenAI)
    assert c.complete(system="s", user="u") == "explicit"


def test_llm_client_from_config_gigachat_wires_token_provider(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "src.query.llm.default_llm_client",
        lambda **kwargs: captured.update(kwargs) or "sentinel",
    )
    fake_provider = SimpleNamespace(get_token=lambda: "tok")
    monkeypatch.setattr(
        "src.query.gigachat_auth.GigaChatTokenProvider",
        lambda **kwargs: fake_provider,
    )
    config = QueryConfig(provider="gigachat", model="m", base_url="u",
                          verify_ssl=False, structured_output="json_object",
                          gigachat_auth_key="auth", gigachat_scope="scope")

    result = llm_client_from_config(config)

    assert result == "sentinel"
    assert captured["model"] == "m"
    assert captured["base_url"] == "u"
    assert captured["verify_ssl"] is False
    assert captured["structured_output"] == "json_object"
    assert captured["api_key_provider"] is fake_provider.get_token
    assert "api_key" not in captured
