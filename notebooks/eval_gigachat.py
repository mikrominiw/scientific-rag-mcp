# notebooks/eval_gigachat.py
"""Generation-quality eval for GigaChat as the answer() LLM, on the same gold
set and judge model as the recorded OpenRouter baseline below, so the
numbers are directly comparable -- no separate live OpenRouter run needed.
Prereq: Qdrant up with the indexed corpus; eval/gold/answers_v1.yaml; both
OPENROUTER_API_KEY (judge) and GIGACHAT_AUTH_KEY (generation) set in .env.
Run: uv run --no-sync python notebooks/eval_gigachat.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.eval import (  # noqa: E402
    JudgeConfig,
    LLMJudge,
    evaluate_answers,
    format_answer_report,
    load_answer_gold,
)
from src.query import QueryConfig, answer, default_llm_client  # noqa: E402

# Recorded baseline: tencent/hy3:free generation, nvidia/nemotron-3-ultra-550b-a55b:free
# judge, same 24 questions (eval/gold/answers_v1.yaml). See DECISIONS.md.
BASELINE = {
    "faithfulness": 0.987,
    "relevance": 0.917,
    "citation_correctness": 0.976,
}


def main():
    gold = load_answer_gold(ROOT / "eval" / "gold" / "answers_v1.yaml")

    jconfig = JudgeConfig.from_env_file()
    judge_llm = default_llm_client(api_key=jconfig.api_key, model=jconfig.model, base_url=jconfig.base_url)
    judge = LLMJudge(judge_llm)

    gconfig = QueryConfig.from_env_file(provider="gigachat")
    report = evaluate_answers(lambda q: answer(q, config=gconfig), gold, judge)
    print(format_answer_report(report))

    print()
    print("=" * 80)
    print("Delta vs recorded baseline (GigaChat - tencent/hy3:free)")
    print("=" * 80)
    for attr, label in (
        ("faithfulness", "faithfulness"),
        ("relevance", "relevance"),
        ("citation_correctness", "citation_correctness"),
    ):
        b = getattr(report.aggregate, attr)
        base = BASELINE[label]
        if b is None:
            print(f"{label:22s} n/a")
        else:
            print(f"{label:22s} {b - base:+.3f}  (baseline={base:.3f}, gigachat={b:.3f})")


if __name__ == "__main__":
    main()
