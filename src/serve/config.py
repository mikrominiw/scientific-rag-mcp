# src/serve/config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.index.config import _default_env_path, _read_env_file


@dataclass
class ServeConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    api_key: str = ""

    @classmethod
    def from_env_file(cls, path: Path | None = None) -> "ServeConfig":
        env = _read_env_file(path if path is not None else _default_env_path())
        return cls(
            host=env.get("SERVE_HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=int(env.get("SERVE_PORT", "8080").strip() or "8080"),
            api_key=env.get("SERVE_API_KEY", "").strip(),
        )
