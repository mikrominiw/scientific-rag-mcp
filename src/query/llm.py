# src/query/llm.py
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable

from openai import APIConnectionError, InternalServerError, RateLimitError

from src.observability import log_retry_attempt

from .config import LLMReliabilityConfig, QueryConfig


def _default_openai_factory():
    from openai import OpenAI  # heavy import, deferred

    return OpenAI


def _langfuse_openai_factory():
    from langfuse.openai import OpenAI  # drop-in wrapper: auto-captures prompts/tokens/latency

    return OpenAI


class LLMClient(ABC):
    """Swappable chat LLM. ``json_schema`` (when given) requests a structured
    JSON response via the OpenAI-compatible ``response_format``."""

    @abstractmethod
    def complete(self, *, system: str, user: str, json_schema: dict | None = None) -> str: ...


class OpenAICompatibleClient(LLMClient):
    """OpenAI-compatible chat client. Serves OpenRouter now and DeepSeek later —
    same class, different ``base_url``/``model``/``api_key``. Lazy: the ``openai``
    import and client construction happen on first ``complete``."""

    def __init__(self, *, api_key: str = "", model: str,
                 base_url: str = "https://openrouter.ai/api/v1", client=None,
                 timeout: float | None = None, verify_ssl: bool = True,
                 structured_output: str = "json_schema",
                 api_key_provider: Callable[[], str] | None = None,
                 openai_factory: Callable[[], type] | None = None) -> None:
        if structured_output not in ("json_schema", "json_object", "none"):
            raise ValueError(f"invalid structured_output: {structured_output!r}")
        self._api_key = api_key
        self._model = model
        self._base_url = base_url
        self._client = client  # injectable for tests; lazily built otherwise
        self._timeout = timeout
        self._verify_ssl = verify_ssl
        self._structured_output = structured_output
        self._api_key_provider = api_key_provider
        self._openai_factory = openai_factory

    def _c(self):
        if self._client is None:
            factory = self._openai_factory
            if factory is None:
                from src.observability import is_tracing_enabled

                factory = _langfuse_openai_factory if is_tracing_enabled() else _default_openai_factory
            OpenAI = factory()

            api_key = self._api_key_provider() if self._api_key_provider else self._api_key
            if not api_key:
                raise RuntimeError(
                    "No LLM API key. Set OPENROUTER_API_KEY in .env (see .env.example)."
                )
            kwargs = {"api_key": api_key, "base_url": self._base_url, "max_retries": 0}
            if self._timeout is not None:
                kwargs["timeout"] = self._timeout
            if not self._verify_ssl:
                import httpx  # heavy import, deferred; only needed when skipping TLS verification

                kwargs["http_client"] = httpx.Client(verify=False)
            self._client = OpenAI(**kwargs)
        if self._api_key_provider is not None:
            # Rotate in a fresh token before each call; GigaChatTokenProvider
            # caches internally and only round-trips when it's actually stale.
            self._client.api_key = self._api_key_provider()
        return self._client

    def complete(self, *, system: str, user: str, json_schema: dict | None = None) -> str:
        kwargs = {}
        if json_schema is not None:
            if self._structured_output == "json_schema":
                kwargs["response_format"] = {"type": "json_schema", "json_schema": json_schema}
            elif self._structured_output == "json_object":
                kwargs["response_format"] = {"type": "json_object"}
            # "none": some providers (e.g. GigaChat) reject response_format outright;
            # rely on the prompt asking for JSON and prompt.parse()'s lenient fallback.
        resp = self._c().chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **kwargs,
        )
        # OpenRouter may return an error-shaped body (HTTP 200, choices=None) when the
        # upstream model fails or rate-limits. Surface that instead of crashing on [0].
        choices = getattr(resp, "choices", None)
        if not choices:
            err = getattr(resp, "error", None)
            raise RuntimeError(
                f"LLM returned no choices (model={self._model}): {err if err else resp!r}"
            )
        return choices[0].message.content or ""


_RETRYABLE_EXCEPTIONS = (RuntimeError, APIConnectionError, RateLimitError, InternalServerError)


class RetryingLLMClient(LLMClient):
    """Wraps any LLMClient, retrying transient failures with exponential
    backoff: our own RuntimeError (OpenRouter's HTTP-200-with-error-body case,
    see OpenAICompatibleClient.complete), APIConnectionError (covers
    APITimeoutError, a subclass), RateLimitError (429), and InternalServerError
    (5xx). Everything else (auth errors, bad request, malformed schema, ...)
    propagates immediately -- retrying those can't help."""

    def __init__(self, inner: LLMClient, *, attempts: int = 5, base_delay_s: float = 5.0) -> None:
        self._inner = inner
        self._attempts = attempts
        self._base_delay_s = base_delay_s

    def complete(self, *, system: str, user: str, json_schema: dict | None = None) -> str:
        for attempt in range(self._attempts):
            try:
                return self._inner.complete(system=system, user=user, json_schema=json_schema)
            except _RETRYABLE_EXCEPTIONS as exc:
                if attempt == self._attempts - 1:
                    raise
                log_retry_attempt(exc, attempt=attempt + 1, max_attempts=self._attempts)
                time.sleep(self._base_delay_s * (2 ** attempt))
        raise AssertionError("unreachable")  # pragma: no cover


def default_llm_client(*, api_key: str = "", model: str, base_url: str,
                        reliability: LLMReliabilityConfig | None = None,
                        verify_ssl: bool = True, structured_output: str = "json_schema",
                        api_key_provider: Callable[[], str] | None = None) -> LLMClient:
    """Build the standard reliability-wrapped LLM client: an OpenAI-compatible
    client with a request timeout, always wrapped in retry-with-backoff. Not
    an experimental knob (unlike RERANK_ENABLED/CONTEXT_ENABLED) -- baseline
    reliability, tunable only via LLMReliabilityConfig's env vars."""
    reliability = reliability or LLMReliabilityConfig.from_env_file()
    inner = OpenAICompatibleClient(api_key=api_key, model=model, base_url=base_url,
                                    timeout=reliability.timeout_s, verify_ssl=verify_ssl,
                                    structured_output=structured_output,
                                    api_key_provider=api_key_provider)
    return RetryingLLMClient(inner, attempts=reliability.retry_attempts,
                              base_delay_s=reliability.retry_base_delay_s)


def llm_client_from_config(config: QueryConfig, *,
                            reliability: LLMReliabilityConfig | None = None) -> LLMClient:
    """Build the reliability-wrapped LLM client for a QueryConfig, selecting the
    provider. GigaChat has no static API key: its Authorization Key only
    unlocks a short-lived OAuth2 access_token (~30 min), so it's wired through
    GigaChatTokenProvider/api_key_provider instead of a fixed api_key."""
    if config.provider == "gigachat":
        from .gigachat_auth import GigaChatTokenProvider  # deferred: only needed for GigaChat

        token_provider = GigaChatTokenProvider(auth_key=config.gigachat_auth_key,
                                                scope=config.gigachat_scope,
                                                verify_ssl=config.verify_ssl)
        return default_llm_client(model=config.model, base_url=config.base_url,
                                   reliability=reliability, verify_ssl=config.verify_ssl,
                                   structured_output=config.structured_output,
                                   api_key_provider=token_provider.get_token)
    return default_llm_client(api_key=config.api_key, model=config.model,
                               base_url=config.base_url, reliability=reliability)
