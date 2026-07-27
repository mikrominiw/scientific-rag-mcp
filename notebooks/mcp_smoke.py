# notebooks/mcp_smoke.py
"""Manual smoke for the MCP server. Start the server first (separate terminal):
    uv run --no-sync python -m src.mcp.server
then run this:
    uv run --no-sync python notebooks/mcp_smoke.py
Connects over streamable-http, lists tools, calls list_books and two searches."""
import asyncio
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from mcp.client.streamable_http import streamablehttp_client

from mcp import ClientSession

URL = "http://127.0.0.1:8000/mcp"


def _frags(result):
    sc = result.structuredContent
    # FastMCP wraps a list return under "result"
    return sc.get("result", sc) if isinstance(sc, dict) else sc


async def main():
    async with streamablehttp_client(URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("tools:", [t.name for t in tools.tools])

            books = await session.call_tool("list_books", {})
            print("\nlist_books:")
            for b in _frags(books):
                print(" ", b)

            ru = await session.call_tool("search", {"query": "теорема Больцано–Коши", "top_k": 3})
            print("\nsearch RU (all books), top 3:")
            for f in _frags(ru):
                print(" ", f["book_id"], f["pages"], round(f["score"], 3))

            cross = await session.call_tool(
                "search", {"query": "теорема о промежуточном значении", "book_id": "lebl", "top_k": 3})
            print("\nsearch RU routed to lebl (cross-lingual), top 3:")
            for f in _frags(cross):
                print(" ", f["book_id"], f["pages"], round(f["score"], 3))


if __name__ == "__main__":
    asyncio.run(main())
