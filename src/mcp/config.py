# src/mcp/config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def _default_env_path() -> Path:
    # src/mcp/config.py -> parents[2] is the repo root.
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
class MCPConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    default_top_k: int = 10
    max_top_k: int = 50

    @classmethod
    def from_env_file(cls, path: Path | None = None) -> "MCPConfig":
        env = _read_env_file(path if path is not None else _default_env_path())
        return cls(
            host=env.get("MCP_HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=int(env.get("MCP_PORT", "8000").strip() or "8000"),
            default_top_k=int(env.get("MCP_DEFAULT_TOP_K", "10").strip() or "10"),
            max_top_k=int(env.get("MCP_MAX_TOP_K", "50").strip() or "50"),
        )
