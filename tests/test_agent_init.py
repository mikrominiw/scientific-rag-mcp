# tests/test_agent_init.py
import asyncio
import types

import src.agent as agent_mod
from src.agent.config import AgentConfig
from src.query.schema import Answer


class FakeGraph:
    def __init__(self, result_state):
        self._result = result_state
        self.invoked_with = None
        self.invoked_config = None

    async def ainvoke(self, state, config=None):
        self.invoked_with = state
        self.invoked_config = config
        return self._result


class FakeChatLLM:
    def bind_tools(self, tools):
        self.bound_tools = tools
        return self


def test_run_agent_wires_components_and_returns_final_answer(monkeypatch):
    expected = Answer(question="q", text="ok", sources=[], retrieved=[])
    fake_graph = FakeGraph({"final_answer": expected, "step_count": 1})
    fake_llm = FakeChatLLM()

    fake_tool = types.SimpleNamespace(name="tool-a")

    async def fake_load_tools(mcp_url):
        assert mcp_url == "http://127.0.0.1:8000/mcp"
        return [fake_tool]

    build_graph_calls = []

    def fake_build_graph(llm_with_tools, tools_by_name, llm_client, *, max_steps):
        build_graph_calls.append((llm_with_tools, tools_by_name, max_steps))
        return fake_graph

    monkeypatch.setattr(agent_mod, "load_agent_tools", fake_load_tools)
    monkeypatch.setattr(agent_mod, "build_agent_llm", lambda config: fake_llm)
    monkeypatch.setattr(agent_mod, "build_graph", fake_build_graph)
    monkeypatch.setattr(agent_mod, "default_llm_client", lambda **kwargs: object())

    cfg = AgentConfig(mcp_url="http://127.0.0.1:8000/mcp", max_steps=5)
    result = agent_mod.run_agent("q", config=cfg)

    assert result is expected
    assert fake_graph.invoked_with["question"] == "q"
    assert fake_graph.invoked_with["step_count"] == 0
    assert build_graph_calls[0][2] == 5  # max_steps threaded through
    assert fake_llm.bound_tools == [fake_tool]


def test_run_agent_mentions_book_id_hint_in_system_message_when_given(monkeypatch):
    expected = Answer(question="q", text="ok", sources=[], retrieved=[])
    fake_graph = FakeGraph({"final_answer": expected, "step_count": 1})

    async def fake_load_tools(mcp_url):
        return []

    monkeypatch.setattr(agent_mod, "load_agent_tools", fake_load_tools)
    monkeypatch.setattr(agent_mod, "build_agent_llm", lambda config: FakeChatLLM())
    monkeypatch.setattr(agent_mod, "build_graph", lambda *a, **k: fake_graph)
    monkeypatch.setattr(agent_mod, "default_llm_client", lambda **kwargs: object())

    agent_mod.run_agent("q", book_id="lebl", config=AgentConfig())

    system_msg = fake_graph.invoked_with["messages"][0]
    assert "lebl" in system_msg.content


def test_run_agent_passes_langfuse_callback_when_tracing_enabled(monkeypatch):
    expected = Answer(question="q", text="ok", sources=[], retrieved=[])
    fake_graph = FakeGraph({"final_answer": expected, "step_count": 1})
    sentinel_callback = object()

    async def fake_load_tools(mcp_url):
        return []

    monkeypatch.setattr(agent_mod, "load_agent_tools", fake_load_tools)
    monkeypatch.setattr(agent_mod, "build_agent_llm", lambda config: FakeChatLLM())
    monkeypatch.setattr(agent_mod, "build_graph", lambda *a, **k: fake_graph)
    monkeypatch.setattr(agent_mod, "default_llm_client", lambda **kwargs: object())
    monkeypatch.setattr(agent_mod, "get_langfuse_callback", lambda: sentinel_callback)

    agent_mod.run_agent("q", config=AgentConfig())

    assert fake_graph.invoked_config == {"callbacks": [sentinel_callback]}


class FakeStreamGraph:
    def __init__(self, steps):
        self._steps = steps
        self.invoked_with = None
        self.invoked_config = None

    async def astream(self, state, config=None, stream_mode=None):
        self.invoked_with = state
        self.invoked_config = config
        assert stream_mode == "updates"
        for step in self._steps:
            yield step


def _collect(async_gen):
    async def _run():
        return [item async for item in async_gen]

    return asyncio.run(_run())


def test_run_agent_stream_emits_tool_call_tool_result_and_answer(monkeypatch):
    from langchain_core.messages import AIMessage

    expected = Answer(question="q", text="ok", sources=[], retrieved=[])
    ai_msg_with_call = AIMessage(content="", tool_calls=[
        {"name": "search", "args": {"query": "q"}, "id": "call-1"},
    ])
    steps = [
        {"agent": {"messages": [ai_msg_with_call], "step_count": 1}},
        {"tools": {"messages": [], "search_log": [{"book_id": "b"}, {"book_id": "c"}]}},
        {"synthesize": {"messages": [], "final_answer": expected}},
    ]
    fake_graph = FakeStreamGraph(steps)

    async def fake_load_tools(mcp_url):
        return [types.SimpleNamespace(name="search")]

    monkeypatch.setattr(agent_mod, "load_agent_tools", fake_load_tools)
    monkeypatch.setattr(agent_mod, "build_agent_llm", lambda config: FakeChatLLM())
    monkeypatch.setattr(agent_mod, "build_graph", lambda *a, **k: fake_graph)
    monkeypatch.setattr(agent_mod, "default_llm_client", lambda **kwargs: object())

    events = _collect(agent_mod.run_agent_stream("q", config=AgentConfig()))

    assert events[0] == ("tool_call", {"tool": "search", "args": {"query": "q"}})
    assert events[1] == ("tool_result", {"n_fragments": 2})
    assert events[2][0] == "answer"
    assert events[2][1]["text"] == "ok"
    assert fake_graph.invoked_with["question"] == "q"


def test_run_agent_stream_skips_tool_call_event_when_agent_has_no_tool_calls(monkeypatch):
    from langchain_core.messages import AIMessage

    expected = Answer(question="q", text="ok", sources=[], retrieved=[])
    steps = [
        {"agent": {"messages": [AIMessage(content="done")], "step_count": 1}},
        {"synthesize": {"messages": [], "final_answer": expected}},
    ]
    fake_graph = FakeStreamGraph(steps)

    async def fake_load_tools(mcp_url):
        return []

    monkeypatch.setattr(agent_mod, "load_agent_tools", fake_load_tools)
    monkeypatch.setattr(agent_mod, "build_agent_llm", lambda config: FakeChatLLM())
    monkeypatch.setattr(agent_mod, "build_graph", lambda *a, **k: fake_graph)
    monkeypatch.setattr(agent_mod, "default_llm_client", lambda **kwargs: object())

    events = _collect(agent_mod.run_agent_stream("q", config=AgentConfig()))

    assert [e[0] for e in events] == ["answer"]


def test_run_agent_passes_empty_callbacks_when_tracing_disabled(monkeypatch):
    expected = Answer(question="q", text="ok", sources=[], retrieved=[])
    fake_graph = FakeGraph({"final_answer": expected, "step_count": 1})

    async def fake_load_tools(mcp_url):
        return []

    monkeypatch.setattr(agent_mod, "load_agent_tools", fake_load_tools)
    monkeypatch.setattr(agent_mod, "build_agent_llm", lambda config: FakeChatLLM())
    monkeypatch.setattr(agent_mod, "build_graph", lambda *a, **k: fake_graph)
    monkeypatch.setattr(agent_mod, "default_llm_client", lambda **kwargs: object())
    monkeypatch.setattr(agent_mod, "get_langfuse_callback", lambda: None)

    agent_mod.run_agent("q", config=AgentConfig())

    assert fake_graph.invoked_config == {}
