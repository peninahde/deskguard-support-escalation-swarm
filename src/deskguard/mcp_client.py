"""The app's MCP client. Every tool call is recorded (caller, tool, arguments, result or error) and logged with the run_id."""

import json
import logging
import sys
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from deskguard.tracing import NullTracer

logger = logging.getLogger("deskguard.mcp")
RESULT_PREVIEW_CHARS = 300


@dataclass
class ToolCallRecord:
    caller: str  # the agent that chose the tool
    tool: str
    arguments: dict
    ok: bool
    result: Any = None
    error: str | None = None
    duration_ms: int = 0


def preview(result: Any) -> str | None:
    """A short text view of a tool's answer for the run record and the trace; the full data stays in the app's memory."""
    if result is None:
        return None
    text = json.dumps(result, ensure_ascii=False, default=str)
    return text if len(text) <= RESULT_PREVIEW_CHARS else text[:RESULT_PREVIEW_CHARS] + "…"


def _plain_result(outcome) -> Any:
    """The tool's answer as plain JSON data, whichever way the server packaged it."""
    structured = outcome.structured_content
    if isinstance(structured, dict) and list(structured) == ["result"]:
        return structured["result"]
    if structured is not None:
        return structured
    return json.loads("".join(part.text for part in outcome.content))


class ToolFailed(Exception):
    """The tool call failed; the message says why, so an agent can adjust its arguments."""


class LogToolClient:
    """Starts the DeskGuard MCP server as a subprocess and calls its tools on behalf of agents."""

    def __init__(self, scenario: str, simulate_failure: bool = False, call_timeout_seconds: float = 20.0, tracer=None) -> None:
        self._tracer = tracer or NullTracer()
        self.scenario = scenario
        self.simulate_failure = simulate_failure
        self.call_timeout_seconds = call_timeout_seconds
        self.records: list[ToolCallRecord] = []
        self._stack = AsyncExitStack()
        self._client: Client | None = None

    async def __aenter__(self) -> "LogToolClient":
        parameters = StdioServerParameters(
            command=sys.executable, args=["-m", "deskguard.mcp_server", "--scenario", self.scenario],
            env={"DESKGUARD_SIMULATE_TOOL_FAILURE": "1" if self.simulate_failure else "0", "PATH": "/usr/bin:/bin"})
        self._client = await self._stack.enter_async_context(Client(parameters))
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self._stack.aclose()

    async def list_tools(self) -> list[dict]:
        """Tool names, descriptions and argument schemas, in a form that can be given to a model."""
        listing = await self._client.list_tools()
        return [{"name": tool.name, "description": tool.description, "input_schema": tool.input_schema} for tool in listing.tools]

    async def call(self, caller: str, tool: str, arguments: dict) -> Any:
        started = time.monotonic()
        record = ToolCallRecord(caller=caller, tool=tool, arguments=dict(arguments), ok=False)
        try:
            with self._tracer.tool(caller, tool, dict(arguments)) as span:
                outcome = await self._client.call_tool(tool, arguments, read_timeout_seconds=self.call_timeout_seconds)
                if outcome.is_error:
                    raise ToolFailed(" ".join(getattr(part, "text", "") for part in outcome.content) or "the tool reported an error")
                record.ok, record.result = True, _plain_result(outcome)
                span.done(output={"ok": True, "result_preview": preview(record.result)})  # only a short preview goes into the trace
                return record.result
        except Exception as problem:
            record.error = str(problem) or type(problem).__name__
            raise ToolFailed(record.error) from problem
        finally:
            record.duration_ms = int((time.monotonic() - started) * 1000)
            self.records.append(record)
            logger.log(logging.INFO if record.ok else logging.ERROR, "tool call %s", "ok" if record.ok else f"failed: {record.error}",
                        extra={"agent": caller, "tool": tool, "duration_ms": record.duration_ms,
                               "status": "ok" if record.ok else "error"})
