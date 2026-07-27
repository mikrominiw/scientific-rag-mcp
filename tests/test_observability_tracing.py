# tests/test_observability_tracing.py
import pytest

from src.observability import tracing
from src.observability.config import TracingConfig


@pytest.fixture(autouse=True)
def _reset_tracing():
    """Every test starts from the disabled state, regardless of what a real
    .env on the developer's machine says or what a previous test left behind."""
    tracing.init_tracing(TracingConfig(enabled=False))
    yield
    tracing.init_tracing(TracingConfig(enabled=False))


def test_disabled_by_default_after_reset():
    assert tracing.is_tracing_enabled() is False


def test_traced_is_a_no_op_returning_fn_unchanged_when_disabled():
    def fn(x):
        return x + 1

    wrapped = tracing.traced("some_span")(fn)

    assert wrapped is fn  # no wrapping at all, not even a thin pass-through wrapper
    assert wrapped(1) == 2


def test_update_current_span_no_op_when_disabled():
    tracing.update_current_span(metadata={"a": 1})  # must not raise, must not import langfuse


def test_log_retry_attempt_no_op_when_disabled():
    tracing.log_retry_attempt(RuntimeError("boom"), attempt=1, max_attempts=3)  # must not raise


def test_get_langfuse_callback_returns_none_when_disabled():
    assert tracing.get_langfuse_callback() is None


def test_init_tracing_enables_flag_without_real_langfuse_server(monkeypatch):
    constructed = {}

    class _FakeLangfuse:
        def __init__(self, **kwargs):
            constructed.update(kwargs)

    monkeypatch.setattr("langfuse.Langfuse", _FakeLangfuse, raising=False)

    tracing.init_tracing(TracingConfig(enabled=True, public_key="pk", secret_key="sk",
                                        host="http://localhost:3000"))

    assert tracing.is_tracing_enabled() is True
    assert constructed == {"public_key": "pk", "secret_key": "sk", "base_url": "http://localhost:3000"}


def test_traced_wraps_via_langfuse_observe_when_enabled(monkeypatch):
    calls = []

    def fake_observe(*, name):
        def decorator(fn):
            def wrapper(*a, **kw):
                calls.append(name)
                return fn(*a, **kw)
            return wrapper
        return decorator

    monkeypatch.setattr("langfuse.observe", fake_observe, raising=False)
    tracing.init_tracing(TracingConfig(enabled=True))

    @tracing.traced("my_span")
    def fn(x):
        return x + 1

    assert fn(1) == 2
    assert calls == ["my_span"]


def test_update_current_span_calls_langfuse_client_when_enabled(monkeypatch):
    received = {}

    class _FakeClient:
        def update_current_span(self, **kwargs):
            received.update(kwargs)

    monkeypatch.setattr("langfuse.get_client", lambda: _FakeClient(), raising=False)
    tracing.init_tracing(TracingConfig(enabled=True))

    tracing.update_current_span(metadata={"n": 3})

    assert received == {"metadata": {"n": 3}}


def test_log_retry_attempt_records_metadata_when_enabled(monkeypatch):
    received = {}

    class _FakeClient:
        def update_current_span(self, **kwargs):
            received.update(kwargs)

    monkeypatch.setattr("langfuse.get_client", lambda: _FakeClient(), raising=False)
    tracing.init_tracing(TracingConfig(enabled=True))

    tracing.log_retry_attempt(RuntimeError("rate limited"), attempt=2, max_attempts=5)

    assert received["metadata"]["retry_attempt"] == 2
    assert received["metadata"]["retry_max_attempts"] == 5
    assert "rate limited" in received["metadata"]["retry_error"]


def test_get_langfuse_callback_returns_handler_when_enabled(monkeypatch):
    sentinel = object()

    class _FakeCallbackHandler:
        def __new__(cls):
            return sentinel

    monkeypatch.setattr("langfuse.langchain.CallbackHandler", _FakeCallbackHandler, raising=False)
    tracing.init_tracing(TracingConfig(enabled=True))

    assert tracing.get_langfuse_callback() is sentinel
