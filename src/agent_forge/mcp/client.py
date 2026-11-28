"""Use tools from any MCP server inside agent-forge agents.

The ``mcp`` SDK is async, while agent-forge's agent loops are synchronous. MCPToolset
bridges the two: it runs the MCP client on a private event loop in a background thread
and exposes each remote tool as an ordinary :class:`~agent_forge.tools.base.Tool` whose
``run`` blocks until the remote call returns.

    with MCPToolset.stdio("agent-forge", ["mcp", "serve", "--root", "./sandbox"]) as mcp:
        agent = ReActAgent(provider, tools=[*mcp.tools, calculator])
        agent.run("Save a note summarizing ./sandbox/README.md")

The connection is opened and closed inside one long-lived task, because the SDK's
transports use anyio task groups, which must be exited by the task that entered them.
Individual tool calls are submitted to the same loop from the calling thread.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import json
import threading
from collections.abc import Coroutine, Iterable
from typing import Any

from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer
from mcp_types import CallToolResult, ListToolsResult
from mcp_types import Tool as MCPToolInfo

from agent_forge.tools.base import Tool


class MCPToolError(RuntimeError):
    """The MCP server reported an error for a tool call."""


def result_to_text(result: CallToolResult) -> str:
    """Flatten an MCP tool result into text for the model."""
    texts = [block.text for block in result.content if getattr(block, "type", None) == "text"]
    if texts:
        return "\n".join(texts)
    if result.structured_content is not None:
        return json.dumps(result.structured_content, indent=2, default=str)
    kinds = sorted({getattr(block, "type", "unknown") for block in result.content})
    return f"(tool returned non-text content: {', '.join(kinds) or 'nothing'})"


class MCPTool(Tool):
    """A remote MCP tool, callable like a local one."""

    def __init__(
        self, info: MCPToolInfo, toolset: MCPToolset, *, name: str, requires_approval: bool
    ) -> None:
        self.info = info
        self.toolset = toolset
        self.name = name
        self.description = info.description or info.title or info.name
        self.requires_approval = requires_approval

    @property
    def input_schema(self) -> dict[str, Any]:
        return dict(self.info.input_schema)

    def run(self, arguments: dict[str, Any]) -> str:
        # Argument validation happens on the server; its errors flow back to the model.
        result = self.toolset.call(self.info.name, arguments)
        text = result_to_text(result)
        if result.is_error:
            raise MCPToolError(text)
        return text


class MCPToolset:
    """A synchronous facade over one MCP server connection."""

    def __init__(
        self,
        server: StdioServerParameters | MCPServer | str,
        *,
        prefix: str = "",
        approval_required: Iterable[str] = (),
        timeout_s: float = 60.0,
    ) -> None:
        """Args:
        server: ``StdioServerParameters`` to launch a subprocess, a Streamable HTTP URL,
            or an in-process ``MCPServer`` (handy for tests).
        prefix: Prepended to tool names, to avoid clashes between servers.
        approval_required: Remote tool names that must go through human approval.
        timeout_s: Timeout for connecting and for each tool call.
        """
        self._server = server
        self.prefix = prefix
        self.approval_required = set(approval_required)
        self.timeout_s = timeout_s
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._client: Client | None = None
        self._stop: asyncio.Event | None = None
        self._main: concurrent.futures.Future[None] | None = None
        self._tools: list[MCPTool] = []

    @classmethod
    def stdio(
        cls,
        command: str,
        args: Iterable[str] = (),
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        **kwargs: Any,
    ) -> MCPToolset:
        params = StdioServerParameters(command=command, args=list(args), env=env, cwd=cwd)
        return cls(params, **kwargs)

    # -- lifecycle ------------------------------------------------------------------

    def __enter__(self) -> MCPToolset:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start(self) -> None:
        if self._loop is not None:
            raise RuntimeError("toolset already started")
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="mcp-client", daemon=True
        )
        self._thread.start()
        ready: concurrent.futures.Future[ListToolsResult] = concurrent.futures.Future()
        self._main = asyncio.run_coroutine_threadsafe(self._session(ready), self._loop)
        try:
            listing = ready.result(timeout=self.timeout_s)
        except BaseException:
            self.close()
            raise
        self._tools = [
            MCPTool(
                info,
                self,
                name=f"{self.prefix}{info.name}",
                requires_approval=info.name in self.approval_required,
            )
            for info in listing.tools
        ]

    async def _session(self, ready: concurrent.futures.Future[ListToolsResult]) -> None:
        self._stop = asyncio.Event()
        try:
            async with Client(self._server) as client:
                self._client = client
                listing = await client.list_tools()
                tools = list(listing.tools)
                while listing.next_cursor:
                    listing = await client.list_tools(cursor=listing.next_cursor)
                    tools.extend(listing.tools)
                ready.set_result(ListToolsResult(tools=tools))
                await self._stop.wait()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
            raise
        finally:
            self._client = None

    def close(self) -> None:
        loop, self._loop = self._loop, None
        if loop is None:
            return
        if self._stop is not None:
            loop.call_soon_threadsafe(self._stop.set)
        if self._main is not None:
            with contextlib.suppress(BaseException):
                self._main.result(timeout=self.timeout_s)
        loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=self.timeout_s)
        loop.close()

    # -- usage ----------------------------------------------------------------------

    @property
    def tools(self) -> list[MCPTool]:
        return list(self._tools)

    def _submit[T](self, coro: Coroutine[Any, Any, T]) -> T:
        if self._loop is None:
            coro.close()
            raise RuntimeError("toolset is not connected; use it as a context manager")
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=self.timeout_s)

    def call(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        if self._client is None:
            raise RuntimeError("toolset is not connected")
        return self._submit(self._client.call_tool(name, arguments))
