"""One DeskGuard run, start to finish: builds everything, runs the swarm, checks the task, and returns a full report.

Each run owns its own call budget, usage counters, MCP connection and run_id, so two runs can happen at the same time without
sharing any state. The task check is computed BEFORE the result is reported, and it is part of the result."""

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx

from deskguard.agents.critic import make_critic
from deskguard.agents.drafter import make_drafter
from deskguard.agents.incident_analyst import make_incident_analyst
from deskguard.agents.knowledge_responder import make_knowledge_responder
from deskguard.agents.pattern_detector import make_pattern_detector
from deskguard.agents.triage import make_triage_agent
from deskguard.call_budget import BudgetExhausted, CallBudget
from deskguard.coverage_score import Handling, score_coverage
from deskguard.graph import build_graph
from deskguard.incident_score import IncidentFinding, score_incident
from deskguard.kb_search import KbIndex, load_articles
from deskguard.logging_setup import new_run_id, redact, set_run_id
from deskguard.mcp_client import LogToolClient, preview
from deskguard.model_client import ModelClient, UsageTracker
from deskguard.policy_checker import Rule, load_rules
from deskguard.settings import DEFAULT_MAX_CALLS, DEFAULT_MODEL
from deskguard.task_verdict import TaskVerdict, judge_run
from deskguard.tracing import NullTracer

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("deskguard.run")


@dataclass
class RunConfig:
    scenario: str
    task: str
    max_calls: int = DEFAULT_MAX_CALLS
    model: str = DEFAULT_MODEL
    simulate_tool_failure: bool = False
    inject_flawed_draft: bool = False
    max_revisions: int = 2


@dataclass
class RunResult:
    run_id: str
    scenario: str
    task: str
    status: str  # completed, failed or stopped
    reason: str  # why it ended this way
    passed: bool  # the task check
    check_reasons: list[str]
    calls_used: int
    call_limit: int
    started_at: str
    ended_at: str
    elapsed_seconds: float
    prompt_tokens: int
    completion_tokens: int
    cost: float
    usage_by_agent: dict
    summary: dict = field(default_factory=dict)  # what the swarm produced, in short
    handoffs: list = field(default_factory=list)
    timeline: list = field(default_factory=list)
    tool_calls: list = field(default_factory=list)
    trace_id: str | None = None
    trace_url: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def score_run(state: dict, tickets: list[dict], logs: list[dict], answer_key: dict, rules: list[Rule]) -> TaskVerdict:
    """The task check: did the swarm find the real incident and its cause, and handle every ticket correctly?"""
    clusters = state.get("confirmed_clusters") or []
    incident = state.get("incident") or {}
    finding = IncidentFinding(declared=bool(clusters), ticket_ids=sorted({i for c in clusters for i in c["ticket_ids"]}),
                              cited_log_ids=incident.get("cited_log_ids", []), causal_deploy_id=incident.get("causal_deploy_id"))
    ticket_ids = [ticket["id"] for ticket in tickets]
    incident_score = score_incident(finding, answer_key, set(ticket_ids), logs)
    handlings = [Handling(ticket_id, draft["kind"], draft["text"]) for ticket_id, draft in (state.get("drafts") or {}).items()]
    return judge_run(incident_score, score_coverage(handlings, ticket_ids, answer_key, rules))


def _summary(state: dict) -> dict:
    drafts = state.get("drafts") or {}
    incident = state.get("incident")
    return {"tickets": len(state.get("tickets", [])),
            "replies": sum(d["kind"] == "reply" for d in drafts.values()),
            "escalations": sum(d["kind"] == "escalation" for d in drafts.values()),
            "incident_declared": bool(state.get("confirmed_clusters")),
            "incident_tickets": sorted({i for c in state.get("confirmed_clusters") or [] for i in c["ticket_ids"]}),
            "root_cause_service": incident.get("root_cause_service") if incident else None,
            "root_cause_code": incident.get("root_cause_code") if incident else None,
            "causal_deploy_id": incident.get("causal_deploy_id") if incident else None,
            "explanation": incident.get("explanation") if incident else None,
            "revisions": max(state.get("revision_count", 1) - 1, 0), "injected_flaw": state.get("injected_flaw"),
            "critic_approved": (state.get("critic_verdict") or {}).get("approved"),
            "revision_trail": state.get("revision_trail", [])}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


async def run_swarm(config: RunConfig, api_key: str, *, transport: httpx.AsyncBaseTransport | None = None,
                    data_dir: Path = ROOT / "data", answer_dir: Path = ROOT / "evaluation" / "answer_keys",
                    run_id: str | None = None, progress=None, tracer_factory=None, metrics=None) -> RunResult:
    """`progress`, if given, is called as progress(run_id, agent, seconds) each time an agent finishes.
    `metrics`, if given, gets metrics.record_run(result) once the run has ended.
    `tracer_factory`, if given, maps a run_id to a tracer; the whole run is then recorded as one trace named by that run_id."""
    run_id = run_id or new_run_id()
    tracer = (tracer_factory or (lambda _: NullTracer()))(run_id)
    with tracer.run(config.task, config.scenario, config.max_calls, config.model):
        result = await _execute(config, api_key, run_id, tracer, transport, data_dir, answer_dir, progress)
        result.trace_id, result.trace_url = tracer.trace_id, tracer.trace_url
        tracer.finish(result)  # the outcome is written onto the trace before it closes
    if metrics:
        metrics.record_run(result)
    return result


async def _execute(config, api_key, run_id, tracer, transport, data_dir, answer_dir, progress) -> RunResult:
    set_run_id(run_id)  # a context variable: concurrent runs each keep their own
    started_at, began = _now(), time.monotonic()
    folder = data_dir / "scenarios" / config.scenario
    tickets = json.loads((folder / "tickets.json").read_text(encoding="utf-8"))
    logs = [json.loads(line) for line in (folder / "logs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    answer_key = json.loads((answer_dir / f"{config.scenario}.json").read_text(encoding="utf-8"))
    rules = load_rules(data_dir / "policies.yaml")

    budget, usage = CallBudget(config.max_calls), UsageTracker()
    options = {"inner_async": transport} if transport else {}
    client = ModelClient(api_key, config.model, budget, usage, tracer=tracer, **options)
    state: dict = {"run_id": run_id, "task": config.task, "tickets": tickets, "logs_scenario": config.scenario,
                   "max_revisions": config.max_revisions}
    tool_records: list = []
    status, reason, verdict = "failed", "", None
    logger.info("run started: %s, call limit %d", config.scenario, config.max_calls, extra={"agent": "runner", "status": "started"})
    try:
        async with LogToolClient(config.scenario, simulate_failure=config.simulate_tool_failure, tracer=tracer) as tools:
            try:
                agents = {"triage": make_triage_agent(client),
                          "knowledge_responder": make_knowledge_responder(client, KbIndex(load_articles(data_dir / "kb"))),
                          "pattern_detector": make_pattern_detector(client, review_stragglers=True),
                          "incident_analyst": make_incident_analyst(client, tools),
                          "drafter": make_drafter(client, rules, inject_flaw=config.inject_flawed_draft),
                          "critic": make_critic(client, rules)}
                reported = 0
                async for snapshot in build_graph(agents, tracer).astream(state, stream_mode="values"):
                    state = snapshot  # keep the latest state, so a stopped run still reports its partial progress
                    for finished in state.get("timeline", [])[reported:]:
                        if progress:
                            progress(run_id, finished["agent"], finished["seconds"])
                    reported = len(state.get("timeline", []))
                verdict = score_run(state, tickets, logs, answer_key, rules)  # the task check, before anything is reported
                status = verdict.status
                reason = "; ".join(verdict.reasons) if verdict.reasons else "Both task checks passed"
            finally:
                tool_records = [{"caller": r.caller, "tool": r.tool, "arguments": r.arguments, "ok": r.ok,
                                 "result": preview(r.result), "error": r.error, "duration_ms": r.duration_ms} for r in tools.records]
    except BudgetExhausted as limit:
        verdict = judge_run(None, None, stop_reason=str(limit))
        status, reason = "stopped", str(limit)
    except Exception as problem:  # any other failure ends the run as failed, with the reason (secrets removed)
        logger.exception("run failed with an unexpected error", extra={"agent": "runner", "status": "failed"})  # full details go to the log
        status, reason = "failed", redact(f"{type(problem).__name__}: {problem}")
        verdict = TaskVerdict(passed=False, status="failed", reasons=[reason])
    finally:
        await client.aclose()

    result = RunResult(
        run_id=run_id, scenario=config.scenario, task=config.task, status=status, reason=reason, passed=bool(verdict and verdict.passed),
        check_reasons=verdict.reasons if verdict else [], calls_used=budget.used, call_limit=config.max_calls,
        started_at=started_at, ended_at=_now(), elapsed_seconds=round(time.monotonic() - began, 2),
        prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens, cost=round(usage.cost, 6),
        usage_by_agent=usage.by_agent, summary=_summary(state), handoffs=state.get("handoffs", []),
        timeline=state.get("timeline", []), tool_calls=tool_records)
    logger.info("run finished: %s (%s)", status, reason[:200], extra={"agent": "runner", "status": status})
    return result


def write_run_record(result: RunResult, directory: Path = Path("runs")) -> Path:
    """Save the full report as JSON (no keys, no prompts) so a run can be inspected later."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{result.run_id}.json"
    path.write_text(json.dumps(asdict(result), indent=2, ensure_ascii=False), encoding="utf-8")
    return path
