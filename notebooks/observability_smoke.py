# notebooks/observability_smoke.py
"""Smoke test: with a real self-hosted Langfuse running (see
docker/langfuse/docker-compose.yml) and TRACING_ENABLED=true in .env, runs one
answer() call and one run_agent() call, then prints the Langfuse UI URL where
the resulting traces should show up.

Prerequisites:
  - docker compose up -d in docker/langfuse/ (self-hosted Langfuse: generate
    SALT/ENCRYPTION_KEY/NEXTAUTH_SECRET with `openssl rand -hex 32` into
    docker/langfuse/.env, then open localhost:3000 to create a project and
    an API key pair).
  - TRACING_ENABLED=true, LANGFUSE_PUBLIC_KEY/SECRET_KEY/HOST set in .env.
  - Qdrant running with an indexed corpus.
  - For the agent call: MCP server running (`uv run --no-sync python -m src.mcp.server`
    in a separate terminal).
Run from the repo root: uv run --no-sync python notebooks/observability_smoke.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.observability import TracingConfig  # noqa: E402


def main() -> None:
    cfg = TracingConfig.from_env_file()
    if not cfg.enabled:
        print("TRACING_ENABLED is false in .env -- set it to true before running this smoke test.")
        return

    from src.agent import run_agent  # noqa: E402 (deferred: only needed here)
    from src.query import answer  # noqa: E402

    print("=== answer() ===")
    a = answer("Что такое предел функции?")
    print(a.text[:200])

    print("\n=== run_agent() ===")
    b = run_agent("Что такое предел функции?")
    print(b.text[:200])

    print(f"\nCheck the trace tree at {cfg.host} (Traces tab in the project you configured).")


if __name__ == "__main__":
    main()
