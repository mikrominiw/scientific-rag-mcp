from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_JOB_URL = "https://paddleocr.aistudio-app.com/api/v2/ocr/jobs"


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
class CloudConfig:
    token: str
    job_url: str = DEFAULT_JOB_URL

    @classmethod
    def from_env_file(cls, path: Path = Path(".env")) -> "CloudConfig":
        env = _read_env_file(path)
        token = env.get("PADDLEOCR_TOKEN", "").strip()
        if not token:
            raise ValueError("PADDLEOCR_TOKEN is missing in .env (see .env.example)")
        return cls(token=token, job_url=env.get("PADDLEOCR_JOB_URL", DEFAULT_JOB_URL).strip())
