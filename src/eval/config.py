# src/eval/config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.index.config import _default_env_path, _read_env_file  # reuse parser + repo-root .env

_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_DEFAULT_JUDGE_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"


@dataclass
class JudgeConfig:
    """LLM-as-judge config for src/eval/generation.py. Shares the OpenRouter
    key/base_url with QueryConfig; only the model is judge-specific — the judge
    should generally be a different (or at least independently swappable) model
    from the one under evaluation."""

    api_key: str = ""
    base_url: str = _DEFAULT_BASE_URL
    model: str = _DEFAULT_JUDGE_MODEL

    @classmethod
    def from_env_file(cls, path: Path | None = None) -> "JudgeConfig":
        env = _read_env_file(path if path is not None else _default_env_path())
        return cls(
            api_key=env.get("OPENROUTER_API_KEY", "").strip(),
            base_url=env.get("OPENROUTER_BASE_URL", _DEFAULT_BASE_URL).strip() or _DEFAULT_BASE_URL,
            model=env.get("GEN_EVAL_JUDGE_MODEL", _DEFAULT_JUDGE_MODEL).strip() or _DEFAULT_JUDGE_MODEL,
        )
