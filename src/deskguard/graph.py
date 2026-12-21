"""The DeskGuard swarm as a LangGraph graph: the wiring only. The agents are passed in, so the wiring is testable without a model.

    triage ─┬─> knowledge_responder ───────────────────────┐
            └─> pattern_detector ─(cluster confirmed?)─┐    ├─> drafter ─> critic ─(approved or out of revisions)─> END
                                   yes: incident_analyst ┴─> findings_ready ┘          └─(needs revision)─> drafter
                                   no: ───────────────────────^

Course method reused: LangGraph worker/evaluator loop with conditional edges, as in the course's sidekick (here the
Critic evaluates the Drafter's replies and sends them back for revision, bounded by max_revisions)."""

import logging
import operator
import time
from datetime import datetime, timezone
from typing import Annotated, Any, Awaitable, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from deskguard.tracing import NullTracer

logger = logging.getLogger("deskguard.agent")
AGENT_NAMES = ("triage", "knowledge_responder", "pattern_detector", "incident_analyst", "drafter", "critic")
AgentFunction = Callable[[dict], Awaitable[dict]]


class SwarmState(TypedDict, total=False):
    """Shared run state. Parallel agents write different keys; lists that several agents append to merge by concatenation."""
    run_id: str
    task: str                                   # the user's task text, passed to the agents as context
    tickets: list[dict]
    logs_scenario: str                          # which scenario the log tool should search
    max_revisions: int
    # written by one agent each
    triage: dict                                # ticket id -> decision
    kb_notes: dict                              # ticket id -> knowledge coverage and answer notes
    confirmed_clusters: list[dict]              # clusters the Pattern Detector confirmed or merged
    rejected_clusters: list[dict]               # bursts the Pattern Detector judged to be routine, with reasons
    proposed_cluster_count: int                 # bursts the cluster function proposed
    incident: dict | None                       # the Incident Analyst's finding
    drafts: dict                                # ticket id -> latest draft (reply or escalation)
    critic_verdict: dict                        # {"approved": bool, "feedback": str, "ticket_feedback": {ticket id: what to fix}}
    approved_drafts: dict                       # ticket id -> draft text the Critic already approved (not reviewed again unless rewritten)
    injected_flaw: dict                         # test hook only: which draft was made flawed on purpose, and the label
    revision_count: int
    # appended to by several agents
    handoffs: Annotated[list[dict], operator.add]   # {"from_agent", "to_agent", "discovered", "info"}
    revision_trail: Annotated[list[dict], operator.add]  # per rewritten draft: {"round", "ticket_id", "feedback", "before", "after"}
    timeline: Annotated[list[dict], operator.add]   # {"agent", "start", "end"} per node execution


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def passed_on(update: dict) -> dict:
    """Never raises: tracing must not be able to break a run."""
    try:
        return _describe_update(update)
    except Exception:
        return {"keys": sorted(update)}


def _describe_update(update: dict) -> dict:
    """A short description of what an agent produced, for the trace: counts and ids, never ticket text or customer names."""
    shown: dict = {}
    for key, value in update.items():
        if key in ("timeline", "handoffs"):
            continue
        if key == "confirmed_clusters":
            shown[key] = [{"incident_id": c["incident_id"], "tickets": len(c["ticket_ids"]), "symptom": c["symptom"]} for c in value]
        elif key == "incident" and value:
            shown[key] = {name: value.get(name) for name in ("root_cause_service", "root_cause_code", "causal_deploy_id", "cited_log_ids", "degraded")}
        elif key == "critic_verdict":
            shown[key] = {"approved": value.get("approved"), "tickets_to_revise": sorted(value.get("ticket_feedback", {})),
                          "policy_violations": len(value.get("policy_violations", []))}
        elif key == "drafts":
            shown[key] = {kind: sum(d["kind"] == kind for d in value.values()) for kind in ("reply", "escalation")}
        elif isinstance(value, dict):
            shown[key] = f"{len(value)} entries"
        elif isinstance(value, list):
            shown[key] = f"{len(value)} items"
        elif isinstance(value, (int, float, bool)) or value is None:
            shown[key] = value
    return shown


def _timed(name: str, agent: AgentFunction, tracer=None) -> AgentFunction:
    """Run an agent and record when it started and ended, so concurrency can be shown from the run itself."""
    active = tracer or NullTracer()

    async def run(state: dict) -> dict:
        start, began = _now(), time.monotonic()
        with active.agent(name) as span:
            update = await agent(state)
            span.done(output=passed_on(update))  # what this agent handed to the rest of the team, as counts and ids
            for handoff in update.get("handoffs", []):
                active.handoff(handoff)
        entry = {"agent": name, "start": start, "end": _now(), "seconds": round(time.monotonic() - began, 3)}
        logger.info("agent finished", extra={"agent": name, "duration_ms": int(entry["seconds"] * 1000), "status": "ok"})
        return {**update, "timeline": [entry]}
    return run


async def _findings_ready(state: dict) -> dict:
    return {}  # a meeting point: the pattern branch ends here whether or not an incident was found


def route_after_pattern(state: dict) -> str:
    return "incident_analyst" if state.get("confirmed_clusters") else "findings_ready"


def route_after_critic(state: dict) -> str:
    if state.get("critic_verdict", {}).get("approved"):
        return END
    return "drafter" if state.get("revision_count", 0) <= state.get("max_revisions", 2) else END


def build_graph(agents: dict[str, AgentFunction], tracer=None):
    """Compile the swarm. `agents` maps each name in AGENT_NAMES to an async function taking the state and returning updates."""
    missing = [name for name in AGENT_NAMES if name not in agents]
    if missing:
        raise ValueError(f"Missing agents: {', '.join(missing)}")

    graph = StateGraph(SwarmState)
    for name in AGENT_NAMES:
        graph.add_node(name, _timed(name, agents[name], tracer))
    graph.add_node("findings_ready", _findings_ready)

    graph.add_edge(START, "triage")
    graph.add_edge("triage", "knowledge_responder")      # these two run at the same time
    graph.add_edge("triage", "pattern_detector")
    graph.add_conditional_edges("pattern_detector", route_after_pattern, ["incident_analyst", "findings_ready"])
    graph.add_edge("incident_analyst", "findings_ready")
    graph.add_edge(["knowledge_responder", "findings_ready"], "drafter")   # the join: waits for both branches
    graph.add_edge("drafter", "critic")
    graph.add_conditional_edges("critic", route_after_critic, ["drafter", END])
    return graph.compile()
