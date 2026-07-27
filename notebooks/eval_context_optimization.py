# notebooks/eval_context_optimization.py
"""Increment 2 measurement: compares generation quality + average context tokens
per question between no context builder (baseline) and TokenBudgetContextBuilder
at a given token budget, across answers_v1.yaml + multihop_v1.yaml gold. Real LLM
calls (generation + judge) -- costs tokens and time, same caveat as
eval_generation.py.
Prereq: Qdrant up with the indexed corpus; OPENROUTER_API_KEY in .env.
Run: uv run --no-sync python notebooks/eval_context_optimization.py
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import src.query as _query_mod  # noqa: E402
from src.chunk.tokenizer import BGEM3TokenCounter  # noqa: E402
from src.eval import (  # noqa: E402
    AnswerMetrics,
    AnswerReport,
    AnswerResult,
    JudgeConfig,
    LLMJudge,
    format_answer_report,
    load_answer_gold,
    score,
)
from src.eval.generation import _macro_average  # noqa: E402
from src.query import (  # noqa: E402
    ANSWER_JSON_SCHEMA,
    QueryConfig,
    TokenBudgetContextBuilder,
    build,
    default_llm_client,
    parse,
)
from src.query.schema import Answer  # noqa: E402

_MAX_WORKERS = 6  # this is a manual measurement script only -- production
# src/eval/generation.evaluate_answers stays sequential

_NOT_FOUND = "В источниках ничего релевантного не найдено."


class _IdentityContextBuilder:
    """No-op stand-in for "context optimization disabled" -- passes sources
    through unchanged, same shape as a real ContextBuilder."""

    def build(self, sources):
        return sources


class _RecordingContextBuilder:
    """Wraps another ContextBuilder, recording the token total of its output on
    every call so the average context size actually sent to the answering LLM
    can be reported (Answer itself does not expose the post-context-builder
    list, only .retrieved (pre-builder) and .sources (cited subset))."""

    def __init__(self, inner, token_counter):
        self._inner = inner
        self._token_counter = token_counter
        self.token_counts: list[int] = []

    def build(self, sources):
        out = self._inner.build(sources)
        self.token_counts.append(sum(self._token_counter(s.text) for s in out))
        return out


def evaluate_answers_parallel(gold, context_builder, qconfig, llm, judge,
                               max_workers: int = _MAX_WORKERS) -> AnswerReport:
    """Same aggregation as src.eval.generation.evaluate_answers, but splits each
    question into a local phase (retrieval + rerank + context-builder) run
    sequentially, and a network phase (generation LLM + judge LLM) run
    concurrently. The local phase uses BGE-M3/cross-encoder torch models that
    are NOT safe to call from multiple threads at once (observed: concurrent
    first use segfaults -- PyTorch crashes when several threads run model
    inference/loading simultaneously); the network phase is pure I/O and
    dominates wall-clock time, so parallelizing just that part is both safe
    and where nearly all the speedup comes from."""
    retriever = _query_mod._default_retriever()

    prepared = []
    for item in gold:
        retrieved = retriever.search(item.question, top_k=qconfig.top_k, book_id=None)
        context_sources = context_builder.build(retrieved) if retrieved else []
        prepared.append((item, context_sources))

    def _one(pair):
        item, context_sources = pair
        if not context_sources:
            ans = Answer(question=item.question, text=_NOT_FOUND)
        else:
            system, user = build(item.question, context_sources)
            raw = llm.complete(system=system, user=user, json_schema=ANSWER_JSON_SCHEMA)
            text, used = parse(raw, context_sources)
            # retrieved/context intentionally aliased here: this Answer is
            # measurement-only, context_sources already IS what the LLM saw,
            # there's no separate pre-builder list worth keeping around.
            ans = Answer(question=item.question, text=text, sources=used,
                         retrieved=context_sources, context=context_sources)
        verdict = judge.judge(item.question, ans, item.key_facts)
        metrics = score(verdict)
        return AnswerResult(item=item, answer=ans, verdict=verdict, metrics=metrics)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_one, prepared))

    aggregate = AnswerMetrics(
        faithfulness=_macro_average(results, "faithfulness"),
        relevance=_macro_average(results, "relevance"),
        citation_correctness=_macro_average(results, "citation_correctness"),
    )
    return AnswerReport(per_question=results, aggregate=aggregate)


def run(label: str, context_builder, gold, judge, qconfig, llm):
    report = evaluate_answers_parallel(gold, context_builder, qconfig, llm, judge)
    print(f"=== {label} ===")
    print(format_answer_report(report))
    counts = context_builder.token_counts
    avg = sum(counts) / len(counts) if counts else 0
    print(f"avg context tokens/question: {avg:.0f}")
    print()


def main():
    gold = (load_answer_gold(ROOT / "eval" / "gold" / "answers_v1.yaml")
            + load_answer_gold(ROOT / "eval" / "gold" / "multihop_v1.yaml"))

    qconfig = QueryConfig.from_env_file()
    llm = default_llm_client(
        api_key=qconfig.api_key, model=qconfig.model, base_url=qconfig.base_url,
    )
    jconfig = JudgeConfig.from_env_file()
    judge_llm = default_llm_client(
        api_key=jconfig.api_key, model=jconfig.model, base_url=jconfig.base_url,
    )
    judge = LLMJudge(judge_llm)

    counter = BGEM3TokenCounter()

    baseline = _RecordingContextBuilder(_IdentityContextBuilder(), counter)
    run("baseline (context optimization disabled)", baseline, gold, judge, qconfig, llm)

    optimized_2000 = _RecordingContextBuilder(TokenBudgetContextBuilder(counter, budget=2000), counter)
    run("context-optimized (token_budget=2000)", optimized_2000, gold, judge, qconfig, llm)

    optimized_4000 = _RecordingContextBuilder(TokenBudgetContextBuilder(counter, budget=4000), counter)
    run("context-optimized (token_budget=4000)", optimized_4000, gold, judge, qconfig, llm)


if __name__ == "__main__":
    main()
