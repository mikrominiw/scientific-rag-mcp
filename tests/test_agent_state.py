# tests/test_agent_state.py
from langchain_core.messages import HumanMessage

from src.agent.state import AgentState


def test_agent_state_accepts_expected_shape():
    state: AgentState = {
        "messages": [HumanMessage("hi")],
        "step_count": 0,
        "search_log": [],
        "question": "hi",
        "final_answer": None,
    }
    assert state["step_count"] == 0
    assert state["search_log"] == []
    assert state["final_answer"] is None
