"""The outage finder built in CrewAI: two agents, two tasks, one crew, and the Finder's discovery handed on as task context.

    Finder task ──(context)──> Investigator task (ConditionalTask: skipped when the Finder found no incident)

Same job, same data, same MCP server and the same check as the LangGraph version (see comparison/common.py). The Finder and
the Investigator follow the same method and reuse the same wording as the full app's Pattern Detector and Incident Analyst.

How the shared allowance works here: CrewAI has no call counter of its own, but its model object accepts an HTTP interceptor,
which is called for every request the model SDK sends, retries included. The interceptor takes one call from the same
CallBudget class the full app uses BEFORE the request leaves (so a call over the limit is never sent) and adds the tokens and
cost from the answer. As in the full app, retries and hidden extra calls made inside the framework therefore count.

Everything a run needs (allowance, usage, MCP connection, agents, crew) is created inside the call and dropped at its end."""

import asyncio
import json
import logging
import os
import time
from typing import Any

# CrewAI sends usage data to its own servers unless told not to; nothing from this project should leave except model calls.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_DISABLE_TRACKING", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

import httpx  # noqa: E402
from crewai import LLM, Agent, Crew, Process, Task  # noqa: E402
from crewai.llms.hooks.base import BaseInterceptor  # noqa: E402
from crewai.tasks.conditional_task import ConditionalTask  # noqa: E402
from crewai.tools import BaseTool  # noqa: E402
from pydantic import BaseModel, Field, create_model  # noqa: E402

from deskguard.agents.incident_analyst import FINDING_PROMPT, SYSTEM_PROMPT as ANALYST_PROMPT, Finding, _compact  # noqa: E402
from deskguard.agents.pattern_detector import MIN_AFFECTED_TICKETS, SYSTEM_PROMPT as FINDER_PROMPT, _describe  # noqa: E402
from deskguard.call_budget import BudgetExhausted, CallBudget  # noqa: E402
from deskguard.cluster_detector import find_ticket_clusters  # noqa: E402
from deskguard.comparison.common import (DEFAULT_TASK, ROOT, ComparisonRow, check_outage_finding, describe_check,  # noqa: E402
                                         describe_finding, load_scenario, traced_outcome)
from deskguard.logging_setup import new_run_id, redact, set_run_id  # noqa: E402
from deskguard.mcp_client import LogToolClient, ToolFailed  # noqa: E402
from deskguard.model_client import NO_REASONING, OPENROUTER_URL, UsageTracker  # noqa: E402
from deskguard.settings import DEFAULT_MAX_CALLS, DEFAULT_MODEL  # noqa: E402
from deskguard.tracing import NullTracer  # noqa: E402

FRAMEWORK = "crewai"
logger = logging.getLogger("deskguard.comparison")
OPENROUTER_BASE = OPENROUTER_URL.removesuffix("/chat/completions")
MAX_OUTPUT_TOKENS = 1000
MAX_AGENT_STEPS = 6  # tool steps plus the final answer
TOOL_TIMEOUT_SECONDS = 30


class OutageDiscovery(BaseModel):
    """What the Finder hands to the Investigator."""
    incident_found: bool
    symptom: str = ""
    ticket_ids: list[str] = Field(default_factory=list)
    first_ticket_at: str = ""
    last_ticket_at: str = ""
    reason: str = ""  # no length limits: CrewAI has no repair step, so a wordy answer must not fail the run


class BudgetInterceptor(BaseInterceptor[httpx.Request, httpx.Response]):
    """Counts every model request CrewAI sends against the shared allowance, adds up tokens and cost from the answers, and records
    each request as one model-call span in the trace (token counts and cost only, never the text)."""

    def __init__(self, budget: CallBudget, usage: UsageTracker, tracer=None, model: str = "") -> None:
        self._budget, self._usage, self._tracer, self._model = budget, usage, tracer or NullTracer(), model
        self._open = None  # the span of the request in flight (CrewAI sends one request at a time)

    @staticmethod
    def _agent_of(request: httpx.Request) -> str:
        try:
            system = json.loads(request.content)["messages"][0]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            return "crewai"
        return "investigator" if "You are Investigator" in system else "finder" if "You are Finder" in system else "crewai"

    def on_outbound(self, message: httpx.Request) -> httpx.Request:
        self._budget.reserve()  # raises BudgetExhausted before the request is sent
        self.close()  # a previous request that never got an answer is closed first
        self._agent = self._agent_of(message)
        manager = self._tracer.generation(self._agent, self._model)
        self._open = (manager, manager.__enter__())
        return self._end_with_a_user_message(message)

    def on_inbound(self, message: httpx.Response) -> httpx.Response:
        usage, finish = {}, ""
        if message.status_code == 200:
            message.read()
            try:
                data = message.json()
                usage, finish = data.get("usage") or {}, (data.get("choices") or [{}])[0].get("finish_reason") or ""
            except ValueError:
                pass
            prompt, completion, cost = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), float(usage.get("cost") or 0)
            self._usage.add(self._agent, prompt, completion, cost)
            if self._open:
                self._open[1].done(usage_details={"input": prompt, "output": completion}, cost_details={"total": cost},
                                   metadata={"agent": self._agent, "finish_reason": finish})
        elif self._open:
            self._open[1].failed(f"HTTP {message.status_code}")
        self.close()
        return message

    def close(self) -> None:
        if self._open:
            manager, self._open = self._open[0], None
            manager.__exit__(None, None, None)

    @staticmethod
    def _end_with_a_user_message(request: httpx.Request) -> httpx.Request:
        """CrewAI's text tool loop ends each request with the model's own previous turn (assistant prefill), which Claude models
        refuse. A one-word user turn is added so the same conversation is accepted; nothing else in the request changes."""
        try:
            body = json.loads(request.content)
        except ValueError:
            return request
        if not body.get("messages") or body["messages"][-1].get("role") != "assistant":
            return request
        body["messages"].append({"role": "user", "content": "Continue."})
        headers = {key: value for key, value in request.headers.items() if key.lower() != "content-length"}
        return httpx.Request(request.method, request.url, headers=headers, content=json.dumps(body).encode(), extensions=request.extensions)

    def on_inbound(self, message: httpx.Response) -> httpx.Response:
        if message.status_code == 200:
            message.read()
            try:
                usage = message.json().get("usage") or {}
            except ValueError:
                usage = {}
            self._usage.add(self._agent, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), float(usage.get("cost") or 0))
        return message


_JSON_TYPES = {"string": str, "integer": int, "number": float, "boolean": bool}


def _arguments_model(name: str, schema: dict) -> type[BaseModel]:
    """The argument model of a tool, built from the JSON schema the MCP server itself published."""
    fields = {}
    for key, spec in schema.get("properties", {}).items():
        kinds = [part.get("type") for part in spec.get("anyOf", [spec])]
        known = next((_JSON_TYPES[kind] for kind in kinds if kind in _JSON_TYPES), Any)
        required = key in schema.get("required", [])
        fields[key] = ((known if required else known | None), Field(... if required else spec.get("default"), description=spec.get("description", "")))
    return create_model(f"{name}_arguments", **fields)


class McpBridge:
    """Lets CrewAI's synchronous tools call the app's MCP client, which lives on the main event loop.
    Ids shown to the model are remembered, so the finding can only cite log lines and deploys a tool really returned."""

    def __init__(self, tools: LogToolClient, loop: asyncio.AbstractEventLoop) -> None:
        self.tools, self.loop, self.shown_ids = tools, loop, set()

    def call(self, name: str, arguments: dict) -> str:
        arguments = {key: value for key, value in arguments.items() if value is not None}
        try:
            result = asyncio.run_coroutine_threadsafe(self.tools.call("investigator", name, arguments), self.loop).result(TOOL_TIMEOUT_SECONDS)
        except ToolFailed as problem:
            return f"The tool failed: {problem}"  # the agent sees why and can adjust its arguments
        compact, ids = _compact(result)
        self.shown_ids |= ids
        return json.dumps(compact, ensure_ascii=False)


def _tool(bridge: McpBridge, name: str, description: str, schema: type[BaseModel]) -> BaseTool:
    """One CrewAI tool for one MCP tool: its name, description and arguments all come from the server's own definition."""
    class LogTool(BaseTool):
        def _run(self, **arguments) -> str:
            return bridge.call(name, arguments)
    return LogTool(name=name, description=description, args_schema=schema)


def build_crew(llm: LLM, bridge: McpBridge, listing: list[dict], tickets: list[dict], task_text: str) -> tuple[Crew, Task, Task]:
    clusters = {f"C{number}": cluster for number, cluster in enumerate(find_ticket_clusters(tickets), start=1)}
    finder = Agent(role="Finder", goal="Find out whether several customers are reporting the same service failure",
                   backstory=FINDER_PROMPT, llm=llm, allow_delegation=False, verbose=False, max_iter=3)
    investigator = Agent(
        role="Investigator", goal="Find the root cause of the reported incident in the service logs",
        backstory=ANALYST_PROMPT.rsplit("Call ONE tool", 1)[0] + "\n" + FINDING_PROMPT, llm=llm, allow_delegation=False, verbose=False,
        max_iter=MAX_AGENT_STEPS,
        tools=[_tool(bridge, tool["name"], tool["description"], _arguments_model(tool["name"], tool["input_schema"])) for tool in listing])
    find_task = Task(
        description=(f"Task from the operator: {task_text}\n\nBursts of similar tickets (JSON):\n"
                     f"{_describe(clusters, {t['id']: t for t in tickets}, {})}\n\nIf one or more bursts are an incident, set incident_found, "
                     "the symptom, ALL ticket_ids that report it and the first and last ticket times. Otherwise incident_found is false."),
        expected_output="The discovery as JSON", agent=finder, output_pydantic=OutageDiscovery)
    investigate_task = ConditionalTask(
        description="The Finder discovered an incident (see context). Use the tools to find its root cause and the deploy behind it, "
                    "then give the finding.",
        expected_output="The incident finding as JSON", agent=investigator, context=[find_task], output_pydantic=Finding,
        condition=lambda output: bool(output.pydantic and output.pydantic.incident_found))
    return Crew(agents=[finder, investigator], tasks=[find_task, investigate_task], process=Process.sequential, verbose=False,
                tracing=False), find_task, investigate_task


def _confirmed(discovery: OutageDiscovery | None, tickets: list[dict]) -> list[dict]:
    """The Finder's claim, checked the same way as in the full app: real ticket ids only, enough of them, times taken from the tickets."""
    if not discovery or not discovery.incident_found:
        return []
    known = {ticket["id"]: ticket for ticket in tickets}
    ids = sorted(dict.fromkeys(i for i in discovery.ticket_ids if i in known))
    if len(ids) < MIN_AFFECTED_TICKETS:
        return []
    times = sorted(known[i]["created_at"] for i in ids)
    return [{"ticket_ids": ids, "symptom": discovery.symptom, "first_ticket_at": times[0], "last_ticket_at": times[-1]}]


class _AgentSpans:
    """Agent spans for the trace. CrewAI tells us when a task is done through a callback, so the Finder's span ends there, the handoff
    is recorded, and the Investigator's span starts. Everything runs in the one worker thread that CrewAI uses."""

    def __init__(self, tracer) -> None:
        self._tracer, self._open = tracer, None

    def begin(self, name: str) -> None:
        manager = self._tracer.agent(name)
        self._open = (manager, manager.__enter__())

    def end(self, output: dict | None = None) -> None:
        if self._open:
            manager, handle = self._open
            self._open = None
            if output is not None:
                handle.done(output=output)
            manager.__exit__(None, None, None)


async def run_outage_finder(scenario: str, api_key: str, *, max_calls: int = DEFAULT_MAX_CALLS, model: str = DEFAULT_MODEL,
                            task: str = DEFAULT_TASK, simulate_tool_failure: bool = False, base_url: str = OPENROUTER_BASE,
                            data_dir=ROOT / "data", answer_dir=ROOT / "evaluation" / "answer_keys", tracer_factory=None) -> ComparisonRow:
    """One run: a fresh run id, trace, allowance, usage, MCP connection, agents and crew."""
    run_id = new_run_id()
    set_run_id(run_id)
    tracer = (tracer_factory or (lambda _: NullTracer()))(run_id)
    with tracer.run(task, scenario, max_calls, model):
        row = await _run(scenario, api_key, run_id, tracer, max_calls, model, task, simulate_tool_failure, base_url, data_dir, answer_dir)
        row.trace_url = tracer.trace_url
        tracer.finish(traced_outcome(row))
    return row


async def _run(scenario, api_key, run_id, tracer, max_calls, model, task, simulate_tool_failure, base_url, data_dir, answer_dir) -> ComparisonRow:
    began = time.monotonic()
    tickets, logs, answer_key = load_scenario(scenario, data_dir, answer_dir)
    budget, usage = CallBudget(max_calls), UsageTracker()  # fresh for every run
    interceptor = BudgetInterceptor(budget, usage, tracer, model)
    llm = LLM(model=model, provider="openai", api_key=api_key, base_url=base_url, interceptor=interceptor,
              max_tokens=MAX_OUTPUT_TOKENS, timeout=60, extra_body={"reasoning": NO_REASONING}, temperature=0)
    status, reason, success, records, clusters, incident, handoff, check = "failed", "", False, [], [], None, None, None
    spans = _AgentSpans(tracer)
    try:
        async with LogToolClient(scenario, simulate_failure=simulate_tool_failure, tracer=tracer) as tools:
            try:
                bridge = McpBridge(tools, asyncio.get_running_loop())
                crew, find_task, investigate_task = build_crew(llm, bridge, await tools.list_tools(), tickets, task)

                def finder_done(output) -> None:
                    nonlocal handoff
                    found = _confirmed(output.pydantic, tickets)
                    spans.end({"incident_found": bool(found), "tickets": len(found[0]["ticket_ids"]) if found else 0})
                    if found:
                        handoff = {"from_agent": "finder", "to_agent": "investigator", "discovered": found[0]["symptom"],
                                   "info": {key: found[0][key] for key in ("ticket_ids", "first_ticket_at", "last_ticket_at")}}
                        tracer.handoff(handoff)
                        spans.begin("investigator")

                find_task.callback = finder_done
                investigate_task.callback = lambda output: spans.end({"root_cause_service": getattr(output.pydantic, "root_cause_service", None),
                                                                      "causal_deploy_id": getattr(output.pydantic, "causal_deploy_id", None)})

                def kickoff():
                    spans.begin("finder")
                    try:
                        return crew.kickoff()
                    finally:
                        spans.end()  # closes whichever agent span is still open
                        interceptor.close()
                try:
                    await asyncio.to_thread(kickoff)  # CrewAI is synchronous; the MCP client stays on this loop
                finally:
                    discovery = find_task.output.pydantic if find_task.output else None
                    clusters = _confirmed(discovery, tickets)
                    finding = investigate_task.output.pydantic if investigate_task.output else None
                    if finding:
                        cited = [i for i in dict.fromkeys(finding.cited_log_ids + [finding.root_cause_log_id]) if i in bridge.shown_ids]
                        incident = {"root_cause_service": finding.root_cause_service, "root_cause_code": finding.root_cause_code,
                                    "cited_log_ids": cited, "causal_deploy_id": finding.causal_deploy_id if finding.causal_deploy_id in bridge.shown_ids else None}
                score = check_outage_finding(clusters, incident, tickets, logs, answer_key)
                success, status, check = score.passed, "completed" if score.passed else "failed", describe_check(score)
                reason = "; ".join(score.reasons) if score.reasons else "Incident and cause found correctly"
            finally:
                records = [{"caller": r.caller, "tool": r.tool, "arguments": r.arguments, "ok": r.ok, "error": r.error} for r in tools.records]
    except Exception as problem:
        if budget.exhausted or isinstance(problem, BudgetExhausted):
            status, reason, success = "stopped", f"model-call limit of {max_calls} reached", False
        else:
            logger.exception("comparison run failed unexpectedly", extra={"agent": "runner", "status": "failed"})
            status, reason, success = "failed", redact(f"{type(problem).__name__}: {problem}"), False
    return ComparisonRow(framework=FRAMEWORK, scenario=scenario, success=success, status=status, reason=reason,
                         model_calls=budget.used, call_limit=max_calls, seconds=round(time.monotonic() - began, 2),
                         prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens, cost=round(usage.cost, 6),
                         handoff=handoff, tool_calls=records, finding=describe_finding(clusters, incident), check=check, run_id=run_id)
