"""Test helper: call MCP tools on a real stdio server process."""
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent
BASE_ENV = {**os.environ, "DATA_DB": str(ROOT / "data" / "saathi_mart.db"), "DOCS_DIR": str(ROOT / "data" / "docs")}


async def _run(server: str, calls: list, env: dict | None):
    params = StdioServerParameters(command=sys.executable, args=["-m", f"mcp_servers.{server}"],
                                   env={**BASE_ENV, **(env or {})}, cwd=str(ROOT))
    out = []
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            for tool, args in calls:
                res = await session.call_tool(tool, args)
                text = "".join(c.text for c in res.content if getattr(c, "type", "") == "text")
                out.append((res.is_error, text))
    return out


def call_tools(server: str, calls: list, env: dict | None = None) -> list:
    """Returns one parsed JSON dict per call (or {'_error': text} when the tool reported an error)."""
    results = []
    for is_error, text in asyncio.run(_run(server, calls, env)):
        results.append({"_error": text} if is_error else json.loads(text))
    return results


def call_tool(server: str, tool: str, args: dict, env: dict | None = None) -> dict:
    return call_tools(server, [(tool, args)], env)[0]
