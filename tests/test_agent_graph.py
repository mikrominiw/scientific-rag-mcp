# tests/test_agent_graph.py
import asyncio

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agent.graph import (
    build_agent_node,
    build_graph,
    build_synthesize_node,
    build_tools_node,
    should_continue,
)


def _state(messages, step_count):
    return {"messages": messages, "step_count": step_count, "search_log": [],
            "question": "q", "final_answer": None}


def test_should_continue_stops_at_max_steps_even_if_llm_wants_more_tools():
    msg = AIMessage(content="", tool_calls=[{"name": "search", "args": {"query": "q"}, "id": "1"}])
    assert should_continue(_state([msg], step_count=5), max_steps=5) == "synthesize"


def test_should_continue_goes_to_tools_when_llm_requests_a_call():
    msg = AIMessage(content="", tool_calls=[{"name": "search", "args": {"query": "q"}, "id": "1"}])
    assert should_continue(_state([msg], step_count=1), max_steps=5) == "tools"


def test_should_continue_ends_when_llm_gives_plain_text():
    msg = AIMessage(content="final text", tool_calls=[])
    assert should_continue(_state([msg], step_count=1), max_steps=5) == "synthesize"


class FakeTool:
    def __init__(self, name, result=None, error=None):
        self.name = name
        self._result = result
        self._error = error

    async def ainvoke(self, args):
        if self._error is not None:
            raise self._error
        return self._result


def test_tools_node_executes_calls_and_logs_search_fragments():
    frag = [{"book_id": "b", "chunk_index": 1, "page_start": 1, "page_end": 1,
             "heading_path": [], "score": 0.9, "text": "t"}]
    node = build_tools_node({"search": FakeTool("search", result=frag)})
    last = AIMessage(content="", tool_calls=[{"name": "search", "args": {"query": "q"}, "id": "call1"}])
    state = _state([last], step_count=1)

    update = asyncio.run(node(state))

    assert update["search_log"] == frag
    assert len(update["messages"]) == 1
    assert update["messages"][0].tool_call_id == "call1"
    assert update["messages"][0].content == str(frag)


def test_tools_node_turns_tool_exception_into_error_message_without_raising():
    node = build_tools_node({"search": FakeTool("search", error=RuntimeError("mcp down"))})
    last = AIMessage(content="", tool_calls=[{"name": "search", "args": {}, "id": "call1"}])
    state = _state([last], step_count=1)

    update = asyncio.run(node(state))

    assert update["search_log"] == []
    assert "error" in update["messages"][0].content.lower()
    assert "mcp down" in update["messages"][0].content


def test_tools_node_reports_unknown_tool_name_as_error():
    node = build_tools_node({})
    last = AIMessage(content="", tool_calls=[{"name": "does_not_exist", "args": {}, "id": "call1"}])
    state = _state([last], step_count=1)

    update = asyncio.run(node(state))

    assert update["search_log"] == []
    assert "error" in update["messages"][0].content.lower()


def test_tools_node_only_logs_search_calls_not_list_books():
    node = build_tools_node({"list_books": FakeTool("list_books", result=[{"book_id": "b"}])})
    last = AIMessage(content="", tool_calls=[{"name": "list_books", "args": {}, "id": "call1"}])
    state = _state([last], step_count=1)

    update = asyncio.run(node(state))

    assert update["search_log"] == []


class FakeChatLLM:
    def __init__(self, response):
        self._response = response
        self.last_messages = None

    async def ainvoke(self, messages):
        self.last_messages = messages
        return self._response


def test_agent_node_appends_response_and_increments_step_count():
    resp = AIMessage(content="", tool_calls=[{"name": "search", "args": {"query": "q"}, "id": "1"}])
    llm = FakeChatLLM(resp)
    node = build_agent_node(llm)
    state = _state([HumanMessage("q")], step_count=0)

    update = asyncio.run(node(state))

    assert update["messages"] == [resp]
    assert update["step_count"] == 1
    assert llm.last_messages == [HumanMessage("q")]


class FakeLLMClient:
    def __init__(self, raw):
        self._raw = raw
        self.called_with = None

    def complete(self, *, system, user, json_schema=None):
        self.called_with = {"system": system, "user": user, "json_schema": json_schema}
        return self._raw


def test_synthesize_node_builds_answer_from_accumulated_search_log():
    frag = {"book_id": "b", "chunk_index": 1, "page_start": 1, "page_end": 1,
            "heading_path": [], "score": 0.9, "text": "body"}
    llm_client = FakeLLMClient('{"answer": "final", "used_source_ids": [1]}')
    node = build_synthesize_node(llm_client)
    state = _state([HumanMessage("q")], step_count=2)
    state["search_log"] = [frag]
    state["question"] = "q"

    update = asyncio.run(node(state))

    ans = update["final_answer"]
    assert ans.question == "q"
    assert ans.text == "final"
    assert [s.n for s in ans.sources] == [1]
    assert [s.n for s in ans.retrieved] == [1]
    assert llm_client.called_with["json_schema"] is not None


def test_synthesize_node_handles_empty_search_log():
    llm_client = FakeLLMClient('{"answer": "не найдено", "used_source_ids": []}')
    node = build_synthesize_node(llm_client)
    state = _state([HumanMessage("q")], step_count=1)
    state["question"] = "q"

    update = asyncio.run(node(state))

    assert update["final_answer"].sources == []
    assert update["final_answer"].retrieved == []


def test_synthesize_node_calls_are_wrapped_in_traced_span(monkeypatch):
    from src.observability import tracing as observability_tracing
    from src.observability.config import TracingConfig

    span_names = []

    def fake_observe(*, name):
        def decorator(fn):
            async def wrapper(*a, **kw):
                span_names.append(name)
                return await fn(*a, **kw)
            return wrapper
        return decorator

    monkeypatch.setattr("langfuse.observe", fake_observe, raising=False)
    observability_tracing.init_tracing(TracingConfig(enabled=True))

    try:
        llm_client = FakeLLMClient('{"answer": "итог", "used_source_ids": []}')
        node = build_synthesize_node(llm_client)
        state = _state([HumanMessage("q")], step_count=1)
        state["search_log"] = []
        state["question"] = "q"

        result = asyncio.run(node(state))
    finally:
        observability_tracing.init_tracing(TracingConfig(enabled=False))

    assert span_names == ["synthesize_llm_call"]
    assert result["final_answer"].text == "итог"


def test_build_graph_runs_until_llm_stops_requesting_tools():
    frag = [{"book_id": "b", "chunk_index": 1, "page_start": 1, "page_end": 1,
             "heading_path": [], "score": 0.9, "text": "body"}]
    search_tool = FakeTool("search", result=frag)
    responses = iter([
        AIMessage(content="", tool_calls=[{"name": "search", "args": {"query": "q"}, "id": "1"}]),
        AIMessage(content="done", tool_calls=[]),
    ])

    class SeqLLM:
        async def ainvoke(self, messages):
            return next(responses)

    llm_client = FakeLLMClient('{"answer": "final", "used_source_ids": [1]}')
    graph = build_graph(SeqLLM(), {"search": search_tool}, llm_client, max_steps=5)

    result = asyncio.run(graph.ainvoke({
        "messages": [SystemMessage("sys"), HumanMessage("q")],
        "step_count": 0, "search_log": [], "question": "q", "final_answer": None,
    }))

    assert result["final_answer"].text == "final"
    assert result["step_count"] == 2  # two agent rounds: search, then stop


def test_build_graph_enforces_max_steps_even_if_llm_keeps_asking_to_search():
    frag = [{"book_id": "b", "chunk_index": 1, "page_start": 1, "page_end": 1,
             "heading_path": [], "score": 0.9, "text": "body"}]
    search_tool = FakeTool("search", result=frag)

    class AlwaysSearchLLM:
        async def ainvoke(self, messages):
            return AIMessage(content="", tool_calls=[{"name": "search", "args": {"query": "q"}, "id": "1"}])

    llm_client = FakeLLMClient('{"answer": "final", "used_source_ids": [1]}')
    graph = build_graph(AlwaysSearchLLM(), {"search": search_tool}, llm_client, max_steps=2)

    result = asyncio.run(graph.ainvoke({
        "messages": [SystemMessage("sys"), HumanMessage("q")],
        "step_count": 0, "search_log": [], "question": "q", "final_answer": None,
    }))

    assert result["step_count"] == 2  # stopped by the guardrail, not by the LLM
    assert result["final_answer"].text == "final"
