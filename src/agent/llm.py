# src/agent/llm.py
from __future__ import annotations

from langchain_openai import ChatOpenAI

from src.query.config import LLMReliabilityConfig

from .config import AgentConfig


def build_agent_llm(config: AgentConfig, *, reliability: LLMReliabilityConfig | None = None) -> ChatOpenAI:
    """Tool-calling chat model for the agent loop's agent_node. Separate from
    src.query.llm.default_llm_client, which graph.synthesize_node uses
    (via its llm_client argument) only for the final structured-output call —
    that client has no tool-calling support, this one has no JSON-schema
    response_format support wired up here; each is used for the job it fits.

    ``max_retries``/``timeout`` come from the same LLMReliabilityConfig as
    default_llm_client's RetryingLLMClient -- without this, a rate-limited free
    model exhausts ChatOpenAI's own default max_retries=2 almost instantly and
    crashes the whole agent run (observed live against a real rate-limited
    OpenRouter model while running notebooks/observability_report.py)."""
    reliability = reliability or LLMReliabilityConfig.from_env_file()
    return ChatOpenAI(api_key=config.api_key, base_url=config.base_url, model=config.model,
                       max_retries=reliability.retry_attempts, request_timeout=reliability.timeout_s)
