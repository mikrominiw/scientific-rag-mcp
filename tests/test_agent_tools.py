# tests/test_agent_tools.py
import asyncio

import src.agent.tools as tools_mod


def test_load_agent_tools_builds_streamable_http_client_and_returns_its_tools(monkeypatch):
    captured = {}

    class FakeClient:
        def __init__(self, servers):
            captured["servers"] = servers

        async def get_tools(self):
            return ["tool-a", "tool-b"]

    monkeypatch.setattr(tools_mod, "MultiServerMCPClient", FakeClient)

    result = asyncio.run(tools_mod.load_agent_tools("http://127.0.0.1:8000/mcp"))

    assert result == ["tool-a", "tool-b"]
    assert captured["servers"] == {
        "mmwrag": {"url": "http://127.0.0.1:8000/mcp", "transport": "streamable_http"},
    }
