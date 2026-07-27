# notebooks/serve_smoke.py
"""Manual smoke for the FastAPI serving layer. Start the server first (separate
terminal, needs Qdrant up + mmwrag indexed + SERVE_API_KEY set in .env):
    uv run --no-sync python -m src.serve.app
then run this:
    uv run --no-sync python notebooks/serve_smoke.py
Hits /healthz and /readyz, then streams one baseline and one agentic answer
(the agentic call additionally needs src.mcp.server running)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import httpx  # noqa: E402

from src.serve.config import ServeConfig  # noqa: E402

cfg = ServeConfig.from_env_file()
BASE = f"http://{cfg.host}:{cfg.port}"
HEADERS = {"Authorization": f"Bearer {cfg.api_key}"}


def _print_stream(path: str, question: str) -> None:
    print(f"\n--- POST {path} ---")
    with httpx.Client(timeout=120.0) as client:
        with client.stream("POST", f"{BASE}{path}", json={"question": question},
                            headers=HEADERS) as resp:
            print("status:", resp.status_code)
            for line in resp.iter_lines():
                if line:
                    print(" ", line)


def main() -> None:
    with httpx.Client() as client:
        print("healthz:", client.get(f"{BASE}/healthz").json())
        print("readyz:", client.get(f"{BASE}/readyz").json())

    _print_stream("/answer", "Что такое модуль непрерывности функции?")
    _print_stream("/answer/agentic",
                   "Сравни определение метрического пространства у Зорича и Lebl")


if __name__ == "__main__":
    main()
