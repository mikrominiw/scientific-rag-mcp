# notebooks/observability_report.py
"""Manual measurement: latency + token usage for answer() vs run_agent(), read
back from a self-hosted Langfuse server via its REST API. Needs Qdrant + the
indexed corpus + a running MCP server (for run_agent()) + a running Langfuse
stack (docker/langfuse/) + TRACING_ENABLED=true in .env.

Only tokens/latency are reported, no monetary cost: both models in use
(tencent/hy3:free via OpenRouter, GigaChat) are free-tier/subscription, so a
dollar figure would be uninformative.

Run from the repo root: uv run --no-sync python notebooks/observability_report.py
"""
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.eval.generation import load_answer_gold  # noqa: E402
from src.observability import TracingConfig  # noqa: E402
from src.query import answer  # noqa: E402

ANSWER_GOLD_PATH = "eval/gold/answers_v1.yaml"
MULTIHOP_GOLD_PATH = "eval/gold/multihop_v1.yaml"
# Sequential on purpose: a ThreadPoolExecutor here was tried and reverted --
# BGE-M3/the reranker crash (native segfault, not a catchable exception) when
# their GPU model is loaded in one worker thread and used from another, which
# looks like a CUDA-context-per-thread conflict on this machine's GPU/driver
# stack (torch + paddlepaddle-gpu coexisting). A process-wide GPU_LOCK
# (src/index/gpu_lock.py) fixed the concurrent-forward-pass race but not this
# deeper native issue, so parallelizing this report isn't safe for now.


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _fetch_generations(cfg: TracingConfig, *, from_ts: float, to_ts: float) -> list[dict]:
    """Pulls every GENERATION-type observation started in [from_ts, to_ts) via
    the legacy (offset-paginated) /api/public/observations endpoint."""
    out: list[dict] = []
    page = 1
    with httpx.Client(base_url=cfg.host, auth=(cfg.public_key, cfg.secret_key), timeout=30.0) as client:
        while True:
            resp = client.get("/api/public/observations", params={
                "type": "GENERATION",
                "fromStartTime": _iso(from_ts),
                "toStartTime": _iso(to_ts),
                "page": page,
                "limit": 100,
            })
            resp.raise_for_status()
            body = resp.json()
            out.extend(body["data"])
            if len(body["data"]) < 100:
                break
            page += 1
    return out


def _summarize(generations: list[dict], *, n_questions: int) -> dict:
    latencies = [g["latency"] for g in generations if g.get("latency") is not None]
    input_tokens = [g["inputTokens"] for g in generations if g.get("inputTokens") is not None]
    output_tokens = [g["outputTokens"] for g in generations if g.get("outputTokens") is not None]
    retried = [g for g in generations if (g.get("metadata") or {}).get("retry_attempt")]
    return {
        "n_generations": len(generations),
        "latency_p50": statistics.median(latencies) if latencies else None,
        "latency_p95": (statistics.quantiles(latencies, n=20)[18] if len(latencies) >= 20
                        else max(latencies) if latencies else None),
        "prompt_tokens_per_question": sum(input_tokens) / n_questions if n_questions else None,
        "completion_tokens_per_question": sum(output_tokens) / n_questions if n_questions else None,
        "share_with_retry": len(retried) / len(generations) if generations else None,
    }


def _print_row(label: str, stats: dict) -> None:
    print(f"{label}:")
    for k, v in stats.items():
        print(f"  {k}: {v}")


def main() -> None:
    cfg = TracingConfig.from_env_file()
    if not cfg.enabled:
        print("TRACING_ENABLED is false in .env -- set it to true before running this report.")
        return

    answer_gold = load_answer_gold(ANSWER_GOLD_PATH)
    t0 = time.time()
    for item in answer_gold:
        answer(item.question, book_id=item.book_id)
    t1 = time.time()

    # This process's own BGE-M3 + reranker (loaded above for answer()) and the
    # separately-running MCP server's own copy of the same models are two full
    # sets of weights fighting over one 6GB GPU -- observed to randomly
    # segfault one process or the other once both are resident. Freeing this
    # process's copy before touching run_agent() (which talks to the MCP
    # server, not this in-process retriever) keeps only one copy on the GPU
    # at a time.
    import gc

    import src.query as query_mod
    query_mod._default_retriever_singleton = None
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass

    from src.agent import run_agent  # noqa: E402 (deferred: only needed for the agent half)

    multihop_gold = load_answer_gold(MULTIHOP_GOLD_PATH)
    t2 = time.time()
    for item in multihop_gold:
        run_agent(item.question)
    t3 = time.time()

    # Langfuse ingests asynchronously (batched flush) -- give it a moment before querying.
    time.sleep(5)

    answer_stats = _summarize(_fetch_generations(cfg, from_ts=t0, to_ts=t1), n_questions=len(answer_gold))
    agent_stats = _summarize(_fetch_generations(cfg, from_ts=t2, to_ts=t3), n_questions=len(multihop_gold))

    _print_row("answer()", answer_stats)
    print()
    _print_row("run_agent()", agent_stats)


if __name__ == "__main__":
    main()
