# src/query/config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.index.config import _default_env_path, _read_env_file  # reuse parser + repo-root .env

_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_DEFAULT_MODEL = "poolside/laguna-m.1:free"
_DEFAULT_GIGACHAT_BASE_URL = "https://gigachat.devices.sberbank.ru/api/v1"
_DEFAULT_GIGACHAT_MODEL = "GigaChat"
_DEFAULT_GIGACHAT_SCOPE = "GIGACHAT_API_PERS"


@dataclass
class QueryConfig:
    api_key: str = ""
    base_url: str = _DEFAULT_BASE_URL
    model: str = _DEFAULT_MODEL
    top_k: int = 8
    provider: str = "openrouter"
    verify_ssl: bool = True
    structured_output: str = "json_schema"
    gigachat_auth_key: str = ""
    gigachat_scope: str = _DEFAULT_GIGACHAT_SCOPE

    @classmethod
    def from_env_file(cls, path: Path | None = None, *, provider: str | None = None) -> "QueryConfig":
        """``provider`` overrides the LLM_PROVIDER env var when given (e.g. for a
        script that always wants GigaChat regardless of the global .env setting)."""
        env = _read_env_file(path if path is not None else _default_env_path())
        provider = provider or env.get("LLM_PROVIDER", "openrouter").strip().lower() or "openrouter"
        top_k = int(env.get("QUERY_TOP_K", "8").strip() or "8")
        if provider == "gigachat":
            return cls(
                provider="gigachat",
                base_url=env.get("GIGACHAT_BASE_URL", _DEFAULT_GIGACHAT_BASE_URL).strip()
                         or _DEFAULT_GIGACHAT_BASE_URL,
                model=env.get("GIGACHAT_MODEL", _DEFAULT_GIGACHAT_MODEL).strip()
                      or _DEFAULT_GIGACHAT_MODEL,
                top_k=top_k,
                verify_ssl=env.get("GIGACHAT_VERIFY_SSL", "true").strip().lower()
                           not in ("0", "false", "no"),
                structured_output=env.get("GIGACHAT_STRUCTURED_OUTPUT", "json_object").strip()
                                  or "json_object",
                gigachat_auth_key=env.get("GIGACHAT_AUTH_KEY", "").strip(),
                gigachat_scope=env.get("GIGACHAT_SCOPE", _DEFAULT_GIGACHAT_SCOPE).strip()
                               or _DEFAULT_GIGACHAT_SCOPE,
            )
        return cls(
            api_key=env.get("OPENROUTER_API_KEY", "").strip(),
            base_url=env.get("OPENROUTER_BASE_URL", _DEFAULT_BASE_URL).strip() or _DEFAULT_BASE_URL,
            model=env.get("OPENROUTER_MODEL", _DEFAULT_MODEL).strip() or _DEFAULT_MODEL,
            top_k=top_k,
            provider="openrouter",
        )


_DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"


@dataclass
class RerankConfig:
    model: str = _DEFAULT_RERANK_MODEL
    fetch_k: int = 50       # sweep 2026-06-06: 50 > 30 (EN hit@10 +14, recovers ALL hit@10)
    device: str = ""        # empty -> auto (cuda if available, else cpu)
    enabled: bool = False
    max_length: int = 512   # reranker truncation cap; knob for long chunks (formulas/tables)

    @classmethod
    def from_env_file(cls, path: Path | None = None) -> "RerankConfig":
        env = _read_env_file(path if path is not None else _default_env_path())
        return cls(
            model=env.get("RERANK_MODEL", _DEFAULT_RERANK_MODEL).strip() or _DEFAULT_RERANK_MODEL,
            fetch_k=int(env.get("RERANK_FETCH_K", "50").strip() or "50"),
            device=env.get("RERANK_DEVICE", "").strip(),
            enabled=env.get("RERANK_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on"),
            max_length=int(env.get("RERANK_MAX_LENGTH", "512").strip() or "512"),
        )


_DEFAULT_CONTEXT_TOKEN_BUDGET = 2000  # measured winner vs. no budget/4000 -- see DECISIONS.md


@dataclass
class ContextConfig:
    enabled: bool = False
    token_budget: int = _DEFAULT_CONTEXT_TOKEN_BUDGET

    @classmethod
    def from_env_file(cls, path: Path | None = None) -> "ContextConfig":
        env = _read_env_file(path if path is not None else _default_env_path())
        return cls(
            enabled=env.get("CONTEXT_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on"),
            token_budget=int(env.get("CONTEXT_TOKEN_BUDGET", str(_DEFAULT_CONTEXT_TOKEN_BUDGET)).strip()
                              or str(_DEFAULT_CONTEXT_TOKEN_BUDGET)),
        )


_DEFAULT_LLM_TIMEOUT_S = 120.0
_DEFAULT_LLM_RETRY_ATTEMPTS = 5
_DEFAULT_LLM_RETRY_BASE_DELAY_S = 5.0


@dataclass
class LLMReliabilityConfig:
    timeout_s: float = _DEFAULT_LLM_TIMEOUT_S
    retry_attempts: int = _DEFAULT_LLM_RETRY_ATTEMPTS
    retry_base_delay_s: float = _DEFAULT_LLM_RETRY_BASE_DELAY_S

    @classmethod
    def from_env_file(cls, path: Path | None = None) -> "LLMReliabilityConfig":
        env = _read_env_file(path if path is not None else _default_env_path())
        return cls(
            timeout_s=float(env.get("LLM_TIMEOUT_S", str(_DEFAULT_LLM_TIMEOUT_S)).strip()
                             or str(_DEFAULT_LLM_TIMEOUT_S)),
            retry_attempts=int(env.get("LLM_RETRY_ATTEMPTS", str(_DEFAULT_LLM_RETRY_ATTEMPTS)).strip()
                                or str(_DEFAULT_LLM_RETRY_ATTEMPTS)),
            retry_base_delay_s=float(
                env.get("LLM_RETRY_BASE_DELAY_S", str(_DEFAULT_LLM_RETRY_BASE_DELAY_S)).strip()
                or str(_DEFAULT_LLM_RETRY_BASE_DELAY_S)),
        )
