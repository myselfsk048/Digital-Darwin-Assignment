"""Starts the three MCP servers (stdio), discovers their tools, and calls them with retry.

Tool names are discovered with list_tools(); nothing here knows which tool belongs to which case."""
import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .config import ROOT, Config
from .trace import Timer, Trace

SERVERS = ["helpdesk_kb", "crm_db", "refund_policy"]


class ToolFailure(Exception):
    """A tool call still failed after the retry. The case is answered as 'abstained'."""


class McpPool:
    """Each server connection lives in its own asyncio task. If a server process dies, only that task is affected,
    so the main loop keeps running and the connection can simply be replaced."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._tasks: dict[str, asyncio.Task] = {}
        self._stops: dict[str, asyncio.Event] = {}
        self._sessions: dict[str, ClientSession] = {}
        self.catalog: dict[str, dict] = {}          # tool name -> {server, description, input_schema}

    async def __aenter__(self):
        for name in SERVERS:
            await self._connect(name)
        for name in SERVERS:
            for tool in (await self._sessions[name].list_tools()).tools:
                self.catalog[tool.name] = {"server": name, "description": tool.description or "",
                                           "input_schema": tool.input_schema}
        return self

    async def __aexit__(self, *exc):
        for name in list(self._tasks):
            await self._disconnect(name)

    async def _runner(self, name: str, ready: asyncio.Future, stop: asyncio.Event) -> None:
        env = {**os.environ, "DATA_DB": self.cfg.data_db, "DOCS_DIR": self.cfg.docs_dir}
        params = StdioServerParameters(command=sys.executable, args=["-m", f"mcp_servers.{name}"], env=env, cwd=str(ROOT))
        try:
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self._sessions[name] = session
                    ready.set_result(True)
                    await stop.wait()
        except BaseException as exc:                      # a dead server ends this task only
            if not ready.done():
                ready.set_exception(RuntimeError(f"could not start MCP server {name}: {exc!r}"))

    async def _connect(self, name: str) -> None:
        ready = asyncio.get_running_loop().create_future()
        stop = asyncio.Event()
        self._tasks[name] = asyncio.create_task(self._runner(name, ready, stop))
        self._stops[name] = stop
        await asyncio.wait_for(ready, timeout=60)

    async def _disconnect(self, name: str) -> None:
        task = self._tasks.pop(name, None)
        stop = self._stops.pop(name, None)
        self._sessions.pop(name, None)
        if task is None:
            return
        stop.set()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=5)
        except BaseException:
            task.cancel()
            try:
                await task
            except BaseException:
                pass

    async def _restart(self, name: str) -> None:
        await self._disconnect(name)
        await self._connect(name)

    def tools_for(self, servers: list[str]) -> dict[str, dict]:
        return {n: t for n, t in self.catalog.items() if t["server"] in servers}

    async def call(self, tool: str, args: dict, trace: Trace, agent: str) -> dict:
        """Call one tool. Retries once; raises ToolFailure if it still fails.
        Bad arguments (the model's mistake) are returned as {"error": ...} so the agent can correct them."""
        server = self.catalog[tool]["server"]
        last_error = "unknown error"
        for attempt in range(1 + self.cfg.tool_retries):
            trace.emit(agent, "tool_call", tool, args, "ok" if attempt == 0 else "retry")
            with Timer() as t:
                try:
                    result = await asyncio.wait_for(self._sessions[server].call_tool(tool, args),
                                                    timeout=self.cfg.tool_timeout_s)
                except Exception as exc:                      # connection lost, timeout, server crashed
                    last_error = f"{type(exc).__name__}: {exc}"
                    trace.emit(agent, "tool_result", tool, {"error": last_error}, "error", t.elapsed)
                    try:
                        await self._restart(server)           # bring the server back for the retry
                    except Exception as restart_exc:
                        last_error += f" (restart failed: {restart_exc})"
                    continue
            text = "".join(c.text for c in result.content if getattr(c, "type", "") == "text")
            if result.is_error:
                if "validation" in text.lower():              # wrong/missing arguments: not an outage
                    trace.emit(agent, "tool_result", tool, {"error": text[:300]}, "error", t.ms)
                    return {"error": f"invalid arguments: {text[:300]}"}
                last_error = text[:300] or "tool reported an error"
                trace.emit(agent, "tool_result", tool, {"error": last_error}, "error", t.ms)
                continue
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                data = {"text": text}
            trace.emit(agent, "tool_result", tool, {"result": _preview(data)}, "ok", t.ms)
            return data
        trace.emit(agent, "error", tool, {"error": last_error}, "error", 0)
        raise ToolFailure(f"{tool} failed after {1 + self.cfg.tool_retries} attempts: {last_error}")


def _preview(data, limit: int = 700):
    """Keep trace lines readable: long results are cut."""
    text = json.dumps(data, ensure_ascii=False)
    return data if len(text) <= limit else text[:limit] + "...(cut)"
