# src/agent/tools.py
from __future__ import annotations

from langchain_mcp_adapters.client import MultiServerMCPClient


async def load_agent_tools(mcp_url: str) -> list:
    """Connect to the running MCP server (src.mcp.server) and fetch its tools
    (search, list_books) as LangChain-compatible tool objects, ready to be
    bound to a ChatOpenAI instance via .bind_tools()."""
    client = MultiServerMCPClient({
        "mmwrag": {"url": mcp_url, "transport": "streamable_http"},
    })
    return await client.get_tools()
