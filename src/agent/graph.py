# src/agent/graph.py
from __future__ import annotations

import asyncio

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from src.observability import traced
from src.query.prompt import ANSWER_JSON_SCHEMA
from src.query.prompt import build as build_answer_prompt
from src.query.prompt import parse as parse_answer
from src.query.schema import Answer

from .sources import dedupe_sources, parse_search_result
from .state import AgentState


def should_continue(state: AgentState, *, max_steps: int) -> str:
    """Conditional-edge router after agent_node. Own step_count guardrail takes
    priority over what the LLM wants: at max_steps we force synthesis even if
    the last message still asks for more tool calls."""
    if state["step_count"] >= max_steps:
        return "synthesize"
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "synthesize"


def build_tools_node(tools_by_name: dict):
    """Executes every tool call the last agent message requested. A failing
    or unknown tool never raises out of the node — it becomes an error-text
    ToolMessage the LLM sees on the next round (guardrail: no crashed graph
    on a flaky MCP connection)."""

    async def tools_node(state: AgentState) -> dict:
        last = state["messages"][-1]
        messages: list[ToolMessage] = []
        search_log: list[dict] = []
        for call in last.tool_calls:
            tool = tools_by_name.get(call["name"])
            try:
                if tool is None:
                    raise KeyError(f"unknown tool: {call['name']}")
                result = await tool.ainvoke(call["args"])
            except Exception as exc:
                messages.append(ToolMessage(content=f"error: {exc}", tool_call_id=call["id"]))
                continue
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
            if call["name"] == "search":
                search_log.extend(parse_search_result(result))
        return {"messages": messages, "search_log": search_log}

    return tools_node


def build_agent_node(llm_with_tools):
    """One tool-calling round: the LLM sees the full message history and
    either asks for another search or returns a final text answer."""

    async def agent_node(state: AgentState) -> dict:
        response = await llm_with_tools.ainvoke(state["messages"])
        return {"messages": [response], "step_count": state["step_count"] + 1}

    return agent_node


async def _traced_complete(llm_client, **kwargs) -> str:
    """Applies @traced fresh on every call (rather than once at module-import
    time) so it reacts to the *current* is_tracing_enabled() -- this node runs
    once per agent turn, not a hot path, so the per-call decoration cost is
    negligible, and it's what lets tests toggle tracing on/off per test."""

    async def _call():
        return await asyncio.to_thread(llm_client.complete, **kwargs)

    return await traced("synthesize_llm_call")(_call)()


def build_synthesize_node(llm_client):
    """Final step: a separate, tool-free, structured-output LLM call over every
    fragment accumulated across all search rounds. Reuses src.query.prompt's
    (build/parse/ANSWER_JSON_SCHEMA) unchanged, so citation formatting/parsing
    stays identical to the single-shot src.query.answer(). Wrapped in
    @traced("synthesize_llm_call") because this call bypasses LangChain (direct
    llm_client.complete()), so the graph-level Langfuse CallbackHandler can't
    see it -- the one manual span in the otherwise-automatic agent trace."""

    async def synthesize_node(state: AgentState) -> dict:
        sources = dedupe_sources(state["search_log"])
        system, user = build_answer_prompt(state["question"], sources)
        raw = await _traced_complete(llm_client, system=system, user=user, json_schema=ANSWER_JSON_SCHEMA)
        text, used = parse_answer(raw, sources)
        answer = Answer(question=state["question"], text=text, sources=used, retrieved=sources,
                         context=sources)
        return {"messages": [AIMessage(content=text)], "final_answer": answer}

    return synthesize_node


def build_graph(llm_with_tools, tools_by_name: dict, llm_client, *, max_steps: int):
    """Assemble the 3-node agent graph:
    START -> agent -> (tools | synthesize) ; tools -> agent ; synthesize -> END.
    should_continue enforces max_steps regardless of what the LLM still wants."""
    graph = StateGraph(AgentState)
    graph.add_node("agent", build_agent_node(llm_with_tools))
    graph.add_node("tools", build_tools_node(tools_by_name))
    graph.add_node("synthesize", build_synthesize_node(llm_client))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        lambda state: should_continue(state, max_steps=max_steps),
        {"tools": "tools", "synthesize": "synthesize"},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("synthesize", END)
    return graph.compile()
