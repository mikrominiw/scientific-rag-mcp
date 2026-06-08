# src/index/config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def _default_env_path() -> Path:
    """Repo-root ``.env`` — anchored to this file, not the current working directory.
    ``src/index/config.py`` -> parents[2] is the repo root. Makes config loading
    independent of where the process was launched (terminal vs IDE run-config)."""
    return Path(__file__).resolve().parents[2] / ".env"


def _read_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not Path(path).exists():
        return out
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        out[key.strip()] = val.strip()
    return out


@dataclass
class IndexConfig:
    host: str = "localhost"
    port: int = 6333
    collection: str = "mmwrag"
    model_name: str = "BAAI/bge-m3"
    batch_size: int = 12
    in_memory: bool = False  # tests use QdrantClient(":memory:")

    @classmethod
    def from_env_file(cls, path: Path | None = None) -> "IndexConfig":
        env = _read_env_file(path if path is not None else _default_env_path())
        return cls(
            host=env.get("QDRANT_HOST", "localhost").strip() or "localhost",
            port=int(env.get("QDRANT_PORT", "6333").strip() or "6333"),
            collection=env.get("QDRANT_COLLECTION", "mmwrag").strip() or "mmwrag",
        )
