# src/query/config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.index.config import _default_env_path, _read_env_file  # reuse parser + repo-root .env

_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_DEFAULT_MODEL = "openrouter/owl-alpha"


@dataclass
class QueryConfig:
    api_key: str = ""
    base_url: str = _DEFAULT_BASE_URL
    model: str = _DEFAULT_MODEL
    top_k: int = 8

    @classmethod
    def from_env_file(cls, path: Path | None = None) -> "QueryConfig":
        env = _read_env_file(path if path is not None else _default_env_path())
        return cls(
            api_key=env.get("OPENROUTER_API_KEY", "").strip(),
            base_url=env.get("OPENROUTER_BASE_URL", _DEFAULT_BASE_URL).strip() or _DEFAULT_BASE_URL,
            model=env.get("OPENROUTER_MODEL", _DEFAULT_MODEL).strip() or _DEFAULT_MODEL,
            top_k=int(env.get("QUERY_TOP_K", "8").strip() or "8"),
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
