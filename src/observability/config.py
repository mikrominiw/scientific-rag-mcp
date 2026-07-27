# src/observability/config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.index.config import _default_env_path, _read_env_file  # reuse parser + repo-root .env

_DEFAULT_HOST = "http://localhost:3000"


@dataclass
class TracingConfig:
    enabled: bool = False
    public_key: str = ""
    secret_key: str = ""
    host: str = _DEFAULT_HOST

    @classmethod
    def from_env_file(cls, path: Path | None = None) -> "TracingConfig":
        env = _read_env_file(path if path is not None else _default_env_path())
        return cls(
            enabled=env.get("TRACING_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on"),
            public_key=env.get("LANGFUSE_PUBLIC_KEY", "").strip(),
            secret_key=env.get("LANGFUSE_SECRET_KEY", "").strip(),
            host=env.get("LANGFUSE_HOST", _DEFAULT_HOST).strip() or _DEFAULT_HOST,
        )
