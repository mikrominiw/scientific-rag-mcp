# src/observability/tracing.py
from __future__ import annotations

from collections.abc import Callable

from .config import TracingConfig

_enabled = False


def init_tracing(config: TracingConfig | None = None) -> None:
    """Sets the module-level enabled flag from TracingConfig and, when enabled,
    constructs the global Langfuse client so langfuse.get_client()/@observe
    pick it up. Called once at import time (bottom of this file) so that
    @traced(...) decorations applied at *import time* in consuming modules
    (src/query/__init__.py, src/agent/graph.py) see the real .env value —
    decorators can't react to config changes made after they're applied."""
    global _enabled
    config = config or TracingConfig.from_env_file()
    _enabled = config.enabled
    if not _enabled:
        return
    from langfuse import Langfuse

    Langfuse(public_key=config.public_key, secret_key=config.secret_key, base_url=config.host)


def is_tracing_enabled() -> bool:
    return _enabled


def traced(name: str) -> Callable:
    """Span decorator factory. Returns ``fn`` completely unchanged (no langfuse
    import at all) when tracing is disabled -- guarantees offline tests/CI
    never need a Langfuse server, and there's zero wrapping overhead."""

    def decorator(fn: Callable) -> Callable:
        if not _enabled:
            return fn
        from langfuse import observe

        return observe(name=name)(fn)

    return decorator


def update_current_span(**kwargs) -> None:
    """No-op when tracing is disabled."""
    if not _enabled:
        return
    from langfuse import get_client

    get_client().update_current_span(**kwargs)


def log_retry_attempt(exc: Exception, *, attempt: int, max_attempts: int) -> None:
    """Records an LLM-call retry on the current span's metadata -- makes
    provider degradation visible on the trace before latency grows enough for
    a user to notice. No-op when tracing is disabled."""
    if not _enabled:
        return
    update_current_span(metadata={
        "retry_attempt": attempt,
        "retry_max_attempts": max_attempts,
        "retry_error": str(exc),
    })


def get_langfuse_callback():
    """Returns a Langfuse CallbackHandler for LangGraph's
    ``graph.ainvoke(..., config={"callbacks": [...]})``, or None when tracing
    is disabled -- callers build an empty callbacks list in that case."""
    if not _enabled:
        return None
    from langfuse.langchain import CallbackHandler

    return CallbackHandler()


init_tracing()
