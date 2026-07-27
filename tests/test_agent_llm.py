# tests/test_agent_llm.py
from langchain_openai import ChatOpenAI

from src.agent.config import AgentConfig
from src.agent.llm import build_agent_llm
from src.query.config import LLMReliabilityConfig


def test_build_agent_llm_returns_a_chat_openai_instance():
    cfg = AgentConfig(api_key="k", base_url="https://example.test/v1", model="m", max_steps=5)
    llm = build_agent_llm(cfg)
    assert isinstance(llm, ChatOpenAI)


def test_build_agent_llm_applies_reliability_max_retries_and_timeout():
    """Regression guard: without this, a rate-limited free model exhausts
    ChatOpenAI's own default max_retries=2 almost instantly and crashes the
    whole agent run -- src.query.llm's RetryingLLMClient only wraps the
    synthesize step's direct client, not this tool-calling one."""
    cfg = AgentConfig(api_key="k", base_url="https://example.test/v1", model="m", max_steps=5)
    reliability = LLMReliabilityConfig(timeout_s=42.0, retry_attempts=7, retry_base_delay_s=1.0)

    llm = build_agent_llm(cfg, reliability=reliability)

    assert llm.max_retries == 7
    assert llm.request_timeout == 42.0


def test_build_agent_llm_defaults_reliability_from_env(monkeypatch):
    monkeypatch.setattr(
        "src.agent.llm.LLMReliabilityConfig",
        type("_Fake", (), {"from_env_file": staticmethod(
            lambda: LLMReliabilityConfig(timeout_s=99.0, retry_attempts=9, retry_base_delay_s=1.0)
        )}),
    )
    cfg = AgentConfig(api_key="k", base_url="https://example.test/v1", model="m", max_steps=5)

    llm = build_agent_llm(cfg)

    assert llm.max_retries == 9
    assert llm.request_timeout == 99.0
