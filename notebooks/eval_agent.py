# notebooks/eval_agent.py
"""Manual comparison: agent (src.agent.run_agent) vs single-shot
(src.query.answer) on eval/gold/multihop_v1.yaml. Needs Qdrant + the indexed
corpus + a running MCP server (`uv run --no-sync python -m src.mcp.server` in
a separate terminal) + OPENROUTER_API_KEY. Run:
    uv run --no-sync python notebooks/eval_agent.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.agent import run_agent  # noqa: E402
from src.eval import (  # noqa: E402
    JudgeConfig,
    LLMJudge,
    evaluate_answers,
    format_answer_report,
    load_answer_gold,
)
from src.query import answer  # noqa: E402
from src.query.llm import default_llm_client  # noqa: E402

GOLD_PATH = "eval/gold/multihop_v1.yaml"


def _answer_fn(question: str):
    return answer(question)  # no book_id hint -> realistic "don't know which book" scenario


def main() -> None:
    gold = load_answer_gold(GOLD_PATH)
    judge_cfg = JudgeConfig.from_env_file()
    judge = LLMJudge(default_llm_client(
        api_key=judge_cfg.api_key, model=judge_cfg.model, base_url=judge_cfg.base_url,
    ))

    print(f"=== baseline answer() on {len(gold)} multihop questions ===")
    baseline_report = evaluate_answers(_answer_fn, gold, judge)
    print(format_answer_report(baseline_report))

    print(f"\n=== agent run_agent() on {len(gold)} multihop questions ===")
    agent_report = evaluate_answers(run_agent, gold, judge)
    print(format_answer_report(agent_report))


if __name__ == "__main__":
    main()
