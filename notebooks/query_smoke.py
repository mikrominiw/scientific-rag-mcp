# notebooks/query_smoke.py
"""Manual e2e for the query stage: real Qdrant + real OpenRouter LLM.

Prerequisites:
  - Qdrant running (docker compose up -d) with a corpus indexed via
    src.index.index_chunks (see README's Quickstart).
  - OPENROUTER_API_KEY in .env (see .env.example).
Run from the repo root: uv run python notebooks/query_smoke.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: print Cyrillic/LaTeX

from src.query import answer

QUESTIONS = [
    "Что такое предел функции?",
    "What is the definition of a continuous function?",
]


def main() -> None:
    for q in QUESTIONS:
        print("=" * 80)
        print("Q:", q)
        a = answer(q)
        print("\nA:", a.text)
        print("\nИсточники (процитированные):")
        for s in a.sources:
            pages = f"с. {s.page_start}" if s.page_start == s.page_end else f"с. {s.page_start}–{s.page_end}"
            print(f"  [{s.n}] {s.book_id}, {pages}")
        print(f"\n(всего извлечено: {len(a.retrieved)})")


if __name__ == "__main__":
    main()
