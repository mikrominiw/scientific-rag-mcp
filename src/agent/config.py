# src/agent/config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.index.config import _default_env_path, _read_env_file
from src.mcp.config import MCPConfig
from src.query.config import _DEFAULT_BASE_URL, _DEFAULT_MODEL


@dataclass
class AgentConfig:
    api_key: str = ""
    base_url: str = _DEFAULT_BASE_URL
    model: str = _DEFAULT_MODEL
    mcp_url: str = "http://127.0.0.1:8000/mcp"
    max_steps: int = 5

    @classmethod
    def from_env_file(cls, path: Path | None = None) -> "AgentConfig":
        env_path = path if path is not None else _default_env_path()
        env = _read_env_file(env_path)
        mcp_cfg = MCPConfig.from_env_file(env_path)
        model = (env.get("AGENT_MODEL", "").strip()
                 or env.get("OPENROUTER_MODEL", "").strip() or _DEFAULT_MODEL)
        return cls(
            api_key=env.get("OPENROUTER_API_KEY", "").strip(),
            base_url=env.get("OPENROUTER_BASE_URL", _DEFAULT_BASE_URL).strip() or _DEFAULT_BASE_URL,
            model=model,
            mcp_url=f"http://{mcp_cfg.host}:{mcp_cfg.port}/mcp",
            max_steps=int(env.get("AGENT_MAX_STEPS", "5").strip() or "5"),
        )
