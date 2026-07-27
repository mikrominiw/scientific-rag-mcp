# tests/test_agent_prompt.py
from src.agent.prompt import AGENT_SYSTEM


def test_agent_system_mentions_the_available_tools():
    assert "search" in AGENT_SYSTEM
    assert "list_books" in AGENT_SYSTEM


def test_agent_system_is_nonempty_text():
    assert isinstance(AGENT_SYSTEM, str)
    assert len(AGENT_SYSTEM) > 50
