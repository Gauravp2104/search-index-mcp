"""Multi-server MCP client over stdio.

Each server runs inside its own long-lived asyncio task that owns the
stdio_client/ClientSession context managers. This matters: the MCP SDK uses
anyio cancel scopes, which must be entered and exited in the *same* task, so
connecting servers concurrently with a shared AsyncExitStack breaks on shutdown.
One task per server also isolates failures: a broken server doesn't take
down the others.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp import ClientSession, types
from mcp.client.stdio import stdio_client

from .config import ServerSpec

log = logging.getLogger(__name__)

TOOL_SEP = "__"  # namespaced tool id: "<server>__<tool>"


@dataclass
class ToolInfo:
    server: str
    name: str
    description: str
    input_schema: dict
    output_schema: dict | None = None   # declared MCP outputSchema, if any
    title: str | None = None
    annotations: dict | None = None     # wire names: readOnlyHint, destructiveHint, ...

    @property
    def qualified_name(self) -> str:
        return f"{self.server}{TOOL_SEP}{self.name}"

    def to_dict(self) -> dict:
        return {
            "id": self.qualified_name,
            "server": self.server,
            "name": self.name,
            "description": self.description,
            "title": self.title,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "annotations": self.annotations,
        }


def _to_tool_info(server: str, t: types.Tool) -> ToolInfo:
    ann = t.annotations.model_dump(mode="json", by_alias=True, exclude_none=True) if t.annotations else None
    return ToolInfo(
        server=server,
        name=t.name,
        description=t.description or "",
        input_schema=t.input_schema or {},
        output_schema=t.output_schema or None,
        title=t.title or (ann or {}).get("title"),
        annotations=ann or None,
    )


async def _patch_tool_schemas(message, call_next):
    """Client middleware: repair tools/list results before the SDK validates them.

    The 2.x SDK requires inputSchema.type; some servers (e.g. filesystem's
    zod-generated schemas) omit it. Every MCP tool input is an object.
    """
    result = await call_next(message)
    if message.method == "tools/list" and isinstance(result, dict):
        for tool in result.get("tools") or []:
            schema = tool.get("inputSchema")
            if not isinstance(schema, dict):
                tool["inputSchema"] = {"type": "object"}
            elif "type" not in schema:
                schema["type"] = "object"
    return result


class ServerConnection:
    def __init__(self, spec: ServerSpec, log_dir: Path | None = None):
        self.spec = spec
        self.log_path = (log_dir / f"{spec.key}.log") if log_dir else None
        self.session: ClientSession | None = None
        self.tools: list[ToolInfo] = []
        self.error: BaseException | None = None
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None

    async def start(self, timeout: float) -> None:
        self._task = asyncio.create_task(self._run(), name=f"mcp:{self.spec.key}")
        try:
            await asyncio.wait_for(self._ready.wait(), timeout)
        except asyncio.TimeoutError:
            self.error = TimeoutError(f"connect timed out after {timeout}s")
            await self.close()
        if self.error:
            raise self.error

    async def _run(self) -> None:
        errlog = open(self.log_path, "w") if self.log_path else sys.stderr
        try:
            async with stdio_client(self.spec.params, errlog=errlog) as (read, write):
                async with ClientSession(read, write, middleware=[_patch_tool_schemas]) as session:
                    await session.initialize()
                    self.tools = await self._list_all_tools(session)
                    self.session = session
                    self._ready.set()
                    await self._stop.wait()
        except BaseException as e:  # noqa: BLE001 - report any startup failure
            if not self._ready.is_set():
                self.error = e
        finally:
            self.session = None
            self._ready.set()
            if errlog is not sys.stderr:
                errlog.close()

    async def _list_all_tools(self, session: ClientSession) -> list[ToolInfo]:
        tools, cursor = [], None
        while True:
            params = types.PaginatedRequestParams(cursor=cursor) if cursor else None
            res = await session.list_tools(params=params)
            tools += [_to_tool_info(self.spec.key, t) for t in res.tools]
            cursor = res.next_cursor
            if not cursor:
                return tools

    async def call_tool(self, name: str, arguments: dict | None, timeout: float) -> types.CallToolResult:
        if not self.session:
            raise RuntimeError(f"server {self.spec.key!r} is not connected")
        return await asyncio.wait_for(self.session.call_tool(name, arguments or {}), timeout)

    async def close(self) -> None:
        self._stop.set()
        if self._task and not self._task.done():
            try:
                await asyncio.wait_for(self._task, 10)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._task.cancel()


class MCPClient:
    """Connects to many MCP servers and exposes a flat, namespaced tool catalog.

    async with MCPClient(specs) as client:
        await client.connect_all()
        tools = client.list_tools()
        result = await client.call_tool("fetch__fetch", {"url": "https://example.com"})
    """

    def __init__(
        self,
        specs: dict[str, ServerSpec],
        connect_timeout: float = 180,
        call_timeout: float = 120,
        max_concurrent: int = 8,
        log_dir: str | Path | None = None,
    ):
        self.log_dir = Path(log_dir) if log_dir else None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self.specs = specs
        self.connect_timeout = connect_timeout
        self.call_timeout = call_timeout
        self.max_concurrent = max_concurrent
        self.connections: dict[str, ServerConnection] = {}
        self.failures: dict[str, str] = {}

    async def __aenter__(self) -> "MCPClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()

    async def connect(self, key: str) -> ServerConnection:
        conn = ServerConnection(self.specs[key], self.log_dir)
        try:
            await conn.start(self.connect_timeout)
        except BaseException as e:  # noqa: BLE001
            self.failures[key] = _describe(e) + _stderr_tail(conn.log_path)
            log.warning("✗ %s: %s", key, self.failures[key])
            raise
        self.connections[key] = conn
        self.failures.pop(key, None)
        log.info("✓ %s (%d tools)", key, len(conn.tools))
        return conn

    async def connect_all(self, keys: list[str] | None = None) -> None:
        sem = asyncio.Semaphore(self.max_concurrent)

        async def one(k: str) -> None:
            async with sem:
                try:
                    await self.connect(k)
                except BaseException:  # noqa: BLE001 - recorded in self.failures
                    pass

        await asyncio.gather(*(one(k) for k in (keys or list(self.specs))))

    def list_tools(self) -> list[ToolInfo]:
        return [t for c in self.connections.values() for t in c.tools]

    async def call_tool(self, qualified_name: str, arguments: dict | None = None) -> types.CallToolResult:
        server, _, tool = qualified_name.partition(TOOL_SEP)
        if server not in self.connections:
            raise KeyError(f"unknown or disconnected server {server!r}")
        return await self.connections[server].call_tool(tool, arguments, self.call_timeout)

    async def close(self) -> None:
        await asyncio.gather(*(c.close() for c in self.connections.values()), return_exceptions=True)
        self.connections.clear()


def _describe(e: BaseException) -> str:
    """Unwrap anyio ExceptionGroups so the real cause is visible."""
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    return f"{type(e).__name__}: {e}"


def _stderr_tail(path: Path | None, lines: int = 3) -> str:
    if not path or not path.exists():
        return ""
    tail = [ln for ln in path.read_text(errors="replace").splitlines() if ln.strip()][-lines:]
    return ("\n    stderr: " + "\n    stderr: ".join(tail)) if tail else ""


def result_to_text(result: types.CallToolResult) -> str:
    """Flatten a CallToolResult into text (handy for the code-mode bridge)."""
    parts: list[str] = []
    for c in result.content:
        if isinstance(c, types.TextContent):
            parts.append(c.text)
        else:
            parts.append(f"[{c.type} content]")
    return "\n".join(parts)


def tool_result_payload(result: types.CallToolResult) -> dict[str, Any]:
    return {
        "is_error": bool(result.is_error),
        "text": result_to_text(result),
        "structured": result.structured_content,
    }
