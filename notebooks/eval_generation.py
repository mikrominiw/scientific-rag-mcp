# notebooks/eval_generation.py
"""Generation-quality eval: end-to-end answer() -> LLMJudge (claim-decomposition)
scoring faithfulness / answer relevance / citation correctness. The LLM IS
called (both for generation and judging) -- unlike src/eval/runner.py, this
costs tokens and time.
Prereq: Qdrant up with the indexed corpus; eval/gold/answers_v1.yaml authored
(a hand-written question/answer gold set for your own corpus -- see
src/eval/generation.py's load_answer_gold for the expected YAML shape);
OPENROUTER_API_KEY in .env.
Run: uv run --no-sync python notebooks/eval_generation.py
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


def main():
    gold = load_answer_gold(ROOT / "eval" / "gold" / "answers_v1.yaml")

    qconfig = QueryConfig.from_env_file()
    jconfig = JudgeConfig.from_env_file()
    judge_llm = default_llm_client(
        api_key=jconfig.api_key, model=jconfig.model, base_url=jconfig.base_url,
    )
    judge = LLMJudge(judge_llm)

    def answer_fn(question: str):
        return answer(question, config=qconfig)

    report = evaluate_answers(answer_fn, gold, judge)
    print(format_answer_report(report))


if __name__ == "__main__":
    main()
