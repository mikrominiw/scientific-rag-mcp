from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.index.config import _default_env_path, _read_env_file


@dataclass
class EmbedServiceConfig:
    host: str = "127.0.0.1"
    port: int = 8090
    enabled: bool = False

    @classmethod
    def from_env_file(cls, path: Path | None = None) -> "EmbedServiceConfig":
        env = _read_env_file(path if path is not None else _default_env_path())
        return cls(
            host=env.get("EMBED_SERVICE_HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=int(env.get("EMBED_SERVICE_PORT", "8090").strip() or "8090"),
            enabled=env.get("EMBED_SERVICE_ENABLED", "false").strip().lower()
                    in ("1", "true", "yes", "on"),
        )
