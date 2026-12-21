"""The outage finder built in LangGraph: two nodes, a conditional edge, and the Finder's handoff recorded in the state.

    finder ─(incident found?)─ yes ─> investigator ─> END
                              no  ─────────────────> END

The two agents are the same logic the full app uses (Pattern Detector as Finder, Incident Analyst as Investigator), so the
comparison measures the framework and not different prompts. Everything a run needs (call allowance, usage counters, MCP
connection, state) is created inside the call and dropped at its end, so runs never influence each other."""

import logging
import time

import httpx
from langgraph.graph import END, START, StateGraph

from deskguard.agents.incident_analyst import make_incident_analyst
from deskguard.agents.pattern_detector import make_pattern_detector
from deskguard.call_budget import BudgetExhausted, CallBudget
from deskguard.comparison.common import (DEFAULT_TASK, ROOT, ComparisonRow, check_outage_finding, describe_check, describe_finding,
                                         load_scenario, traced_outcome)
from deskguard.graph import SwarmState, _timed
from deskguard.logging_setup import new_run_id, redact, set_run_id
from deskguard.mcp_client import LogToolClient
from deskguard.model_client import ModelClient, UsageTracker
from deskguard.settings import DEFAULT_MAX_CALLS, DEFAULT_MODEL
from deskguard.tracing import NullTracer

FRAMEWORK = "langgraph"
logger = logging.getLogger("deskguard.comparison")


def build_outage_finder(finder, investigator, tracer=None):
    graph = StateGraph(SwarmState)
    graph.add_node("finder", _timed("pattern_detector", finder, tracer))  # the same agents as the full app, so the same names
    graph.add_node("investigator", _timed("incident_analyst", investigator, tracer))
    graph.add_edge(START, "finder")
    graph.add_conditional_edges("finder", lambda state: "investigator" if state.get("confirmed_clusters") else END,
                                {"investigator": "investigator", END: END})
    graph.add_edge("investigator", END)
    return graph.compile()


async def run_outage_finder(scenario: str, api_key: str, *, max_calls: int = DEFAULT_MAX_CALLS, model: str = DEFAULT_MODEL,
                            task: str = DEFAULT_TASK, simulate_tool_failure: bool = False,
                            transport: httpx.AsyncBaseTransport | None = None, data_dir=ROOT / "data",
                            answer_dir=ROOT / "evaluation" / "answer_keys", tracer_factory=None) -> ComparisonRow:
    """One run: a fresh run id, trace, allowance, usage, MCP connection and state."""
    run_id = new_run_id()
    set_run_id(run_id)
    tracer = (tracer_factory or (lambda _: NullTracer()))(run_id)
    with tracer.run(task, scenario, max_calls, model):
        row = await _run(scenario, api_key, run_id, tracer, max_calls, model, task, simulate_tool_failure, transport, data_dir, answer_dir)
        row.trace_url = tracer.trace_url
        tracer.finish(traced_outcome(row))
    return row


async def _run(scenario, api_key, run_id, tracer, max_calls, model, task, simulate_tool_failure, transport, data_dir, answer_dir) -> ComparisonRow:
    began = time.monotonic()
    tickets, logs, answer_key = load_scenario(scenario, data_dir, answer_dir)
    budget, usage = CallBudget(max_calls), UsageTracker()  # fresh for every run
    client = ModelClient(api_key, model, budget, usage, tracer=tracer, **({"inner_async": transport} if transport else {}))
    state: dict = {"task": task, "tickets": tickets, "logs_scenario": scenario}
    status, reason, success, records, check = "failed", "", False, [], None
    try:
        async with LogToolClient(scenario, simulate_failure=simulate_tool_failure, tracer=tracer) as tools:
            try:
                workflow = build_outage_finder(make_pattern_detector(client), make_incident_analyst(client, tools), tracer)
                state = await workflow.ainvoke(state)
                score = check_outage_finding(state.get("confirmed_clusters") or [], state.get("incident"), tickets, logs, answer_key)
                success, status, check = score.passed, "completed" if score.passed else "failed", describe_check(score)
                reason = "; ".join(score.reasons) if score.reasons else "Incident and cause found correctly"
            finally:
                records = [{"caller": r.caller, "tool": r.tool, "arguments": r.arguments, "ok": r.ok, "error": r.error}
                           for r in tools.records]
    except BudgetExhausted as limit:
        status, reason = "stopped", str(limit)
    except Exception as problem:
        logger.exception("comparison run failed unexpectedly", extra={"agent": "runner", "status": "failed"})
        status, reason = "failed", redact(f"{type(problem).__name__}: {problem}")
    finally:
        await client.aclose()
    clusters = state.get("confirmed_clusters") or []
    handoff = next(iter(state.get("handoffs") or []), None)
    return ComparisonRow(framework=FRAMEWORK, scenario=scenario, success=success, status=status, reason=reason,
                         model_calls=budget.used, call_limit=max_calls, seconds=round(time.monotonic() - began, 2),
                         prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens, cost=round(usage.cost, 6),
                         handoff=handoff, tool_calls=records, finding=describe_finding(clusters, state.get("incident")), check=check,
                         run_id=run_id)
