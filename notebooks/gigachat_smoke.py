# notebooks/gigachat_smoke.py
"""Smoke test: GigaChat as the LLM backend for answer(), via QueryConfig's
gigachat provider path -- GigaChatTokenProvider exchanges GIGACHAT_AUTH_KEY
for an OAuth2 access_token and refreshes it automatically, no manual token
paste needed.

Prerequisites:
  - Qdrant running (docker compose up -d) with a corpus indexed via
    src.index.index_chunks (see README's Quickstart).
  - GIGACHAT_AUTH_KEY (and optionally GIGACHAT_BASE_URL/MODEL/VERIFY_SSL) set
    in .env (see .env.example).
Run from the repo root: uv run python notebooks/gigachat_smoke.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: print Cyrillic/LaTeX

from src.query import QueryConfig, answer

QUESTIONS = [
    "Что такое предел функции?",
]


def main() -> None:
    config = QueryConfig.from_env_file(provider="gigachat")
    for q in QUESTIONS:
        print("=" * 80)
        print("Q:", q)
        a = answer(q, config=config)
        print("\nA:", a.text)
        print("\nИсточники (процитированные):")
        for s in a.sources:
            pages = f"с. {s.page_start}" if s.page_start == s.page_end else f"с. {s.page_start}-{s.page_end}"
            print(f"  [{s.n}] {s.book_id}, {pages}")
        print(f"\n(всего извлечено: {len(a.retrieved)})")


if __name__ == "__main__":
    main()
