# src/agent/state.py
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from src.query.schema import Answer


class AgentState(TypedDict):
    """State threaded through the agent graph.
    ``messages`` accumulates via LangGraph's add_messages reducer (append, not
    replace). ``search_log`` accumulates via list-concat (operator.add) so each
    tools_node call can just return its own new fragments, not the whole history.
    ``question``/``final_answer`` are set once (initial state / synthesize_node)."""

    messages: Annotated[list[BaseMessage], add_messages]
    step_count: int
    search_log: Annotated[list[dict], operator.add]
    question: str
    final_answer: Answer | None
