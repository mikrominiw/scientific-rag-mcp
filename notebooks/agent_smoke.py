# notebooks/agent_smoke.py
"""Manual smoke for the agent. Start the MCP server first (separate terminal):
    uv run --no-sync python -m src.mcp.server
then run this (needs OPENROUTER_API_KEY in .env):
    uv run --no-sync python notebooks/agent_smoke.py
Prints the raw search_log fragment shape (to confirm parse_search_result's
assumptions) and the final Answer for a question that should need two searches
routed to different books."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.agent import run_agent  # noqa: E402

QUESTION = (
    "Сравните теорему о промежуточном значении непрерывной функции у Зорича "
    "и в книге Lebl «Basic Analysis» — совпадает ли она по сути?"
)


def main() -> None:
    answer = run_agent(QUESTION)
    print("question:", answer.question)
    print("\nанswer text:\n", answer.text)
    print("\nsources (cited):")
    for s in answer.sources:
        print(f"  [{s.n}] {s.book_id} p.{s.page_start}-{s.page_end}")
    print("\nretrieved (all found across rounds):")
    for s in answer.retrieved:
        print(f"  [{s.n}] {s.book_id} p.{s.page_start}-{s.page_end}")


if __name__ == "__main__":
    main()
