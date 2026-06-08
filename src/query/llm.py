# src/query/llm.py
from __future__ import annotations

from abc import ABC, abstractmethod


class LLMClient(ABC):
    """Swappable chat LLM. ``json_schema`` (when given) requests a structured
    JSON response via the OpenAI-compatible ``response_format``."""

    @abstractmethod
    def complete(self, *, system: str, user: str, json_schema: dict | None = None) -> str: ...


class OpenAICompatibleClient(LLMClient):
    """OpenAI-compatible chat client. Serves OpenRouter now and DeepSeek later —
    same class, different ``base_url``/``model``/``api_key``. Lazy: the ``openai``
    import and client construction happen on first ``complete``."""

    def __init__(self, *, api_key: str, model: str,
                 base_url: str = "https://openrouter.ai/api/v1", client=None) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url
        self._client = client  # injectable for tests; lazily built otherwise

    def _c(self):
        if self._client is None:
            from openai import OpenAI  # heavy import, deferred

            if not self._api_key:
                raise RuntimeError(
                    "No LLM API key. Set OPENROUTER_API_KEY in .env (see .env.example)."
                )
            self._client = OpenAI(api_key=self._api_key, base_url=self._base_url)
        return self._client

    def complete(self, *, system: str, user: str, json_schema: dict | None = None) -> str:
        kwargs = {}
        if json_schema is not None:
            kwargs["response_format"] = {"type": "json_schema", "json_schema": json_schema}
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
