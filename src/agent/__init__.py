# src/agent/__init__.py
from __future__ import annotations

import asyncio
import dataclasses

from langchain_core.messages import HumanMessage, SystemMessage

from src.observability import get_langfuse_callback
from src.query.llm import default_llm_client
from src.query.schema import Answer

from .config import AgentConfig
from .graph import build_graph
from .llm import build_agent_llm
from .prompt import AGENT_SYSTEM
from .tools import load_agent_tools


async def _build_agent(question: str, *, book_id: str | None, config: AgentConfig):
    """Shared setup for both run_agent() (single ainvoke) and run_agent_stream()
    (astream): load MCP tools, bind them to the tool-calling LLM, build the
    3-node graph, and assemble the initial state/Langfuse callback config.
    Factored out so both entry points build the exact same graph the same way."""
    tools = await load_agent_tools(config.mcp_url)
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = build_agent_llm(config).bind_tools(tools)
    llm_client = default_llm_client(api_key=config.api_key, model=config.model, base_url=config.base_url)
    graph = build_graph(llm_with_tools, tools_by_name, llm_client, max_steps=config.max_steps)

    system = AGENT_SYSTEM
    if book_id:
        system += (
            f" Пользователь интересуется книгой '{book_id}', но при необходимости "
            "сравнения или если в ней нет ответа, ищи и в других книгах."
        )

    initial_state = {
        "messages": [SystemMessage(system), HumanMessage(question)],
        "step_count": 0,
        "search_log": [],
        "question": question,
        "final_answer": None,
    }
    callback = get_langfuse_callback()
    invoke_config = {"callbacks": [callback]} if callback else {}
    return graph, initial_state, invoke_config


async def _run_agent_async(question: str, *, book_id: str | None, config: AgentConfig) -> Answer:
    graph, initial_state, invoke_config = await _build_agent(question, book_id=book_id, config=config)
    result = await graph.ainvoke(initial_state, config=invoke_config)
    return result["final_answer"]


def run_agent(question: str, *, book_id: str | None = None, config: AgentConfig | None = None) -> Answer:
    """Multi-step retrieval agent (LangGraph) over the MCP search tools. Returns
    the same Answer shape as src.query.answer, so it works with the existing
    src.eval.generation harness (evaluate_answers/LLMJudge) unchanged."""
    cfg = config or AgentConfig.from_env_file()
    return asyncio.run(_run_agent_async(question, book_id=book_id, config=cfg))


async def run_agent_stream(question: str, *, book_id: str | None = None,
                            config: AgentConfig | None = None):
    """Async generator yielding (event_name, payload) tuples as the agent graph
    progresses, using LangGraph's native astream(stream_mode="updates") --
    one dict per step, keyed by the node that just ran:
      - "agent" step with tool_calls on its message -> one "tool_call" event
        per requested call: {"tool": name, "args": args};
      - "tools" step -> one "tool_result" event summarizing the round:
        {"n_fragments": len(search_log delta)};
      - "synthesize" step -> the final "answer" event: the Answer as a dict.
    Used by src.serve for SSE; run_agent() above is unchanged and remains the
    simple non-streaming entry point used by src.eval.generation."""
    cfg = config or AgentConfig.from_env_file()
    graph, initial_state, invoke_config = await _build_agent(question, book_id=book_id, config=cfg)
    async for step in graph.astream(initial_state, config=invoke_config, stream_mode="updates"):
        for node_name, delta in step.items():
            if node_name == "agent":
                last = delta["messages"][-1]
                for call in getattr(last, "tool_calls", None) or []:
                    yield "tool_call", {"tool": call["name"], "args": call["args"]}
            elif node_name == "tools":
                yield "tool_result", {"n_fragments": len(delta.get("search_log", []))}
            elif node_name == "synthesize":
                yield "answer", dataclasses.asdict(delta["final_answer"])
