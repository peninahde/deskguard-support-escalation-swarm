"""What both frameworks share, so they are judged the same way: the inputs, the checkable result, and one result row.

The small workflow, "outage finder": agent 1 (Finder) reads a scenario's tickets and discovers whether an incident is under way;
it hands the incident (symptom, ticket ids, time window) to agent 2 (Investigator), which uses the MCP log tools to name the
root cause and the deploy behind it. The result is checkable against the scenario's answer key with the same incident score the
full DeskGuard app uses. A row is a success only when that check passes."""

import json
from dataclasses import dataclass, field
from pathlib import Path

from deskguard.incident_score import IncidentFinding, score_incident

ROOT = Path(__file__).resolve().parents[3]
INPUTS = ("payment_outage", "login_outage", "invoice_outage")  # the three inputs each framework is run on
DEFAULT_TASK = "Find out whether customers are affected by an outage and what caused it."


@dataclass
class ComparisonRow:
    """One row of the comparison table: one input run through one framework."""
    framework: str
    scenario: str
    success: bool
    status: str  # completed, failed or stopped
    reason: str
    model_calls: int
    call_limit: int
    seconds: float
    prompt_tokens: int
    completion_tokens: int
    cost: float
    handoff: dict | None = None  # what the Finder discovered, who received it, and the information passed
    tool_calls: list = field(default_factory=list)  # caller, tool, arguments, ok, error
    finding: dict | None = None
    check: dict | None = None  # the result check in detail: what was compared with the answer key
    run_id: str = ""  # the same id appears in the logs and as the trace's metadata
    trace_url: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def load_scenario(scenario: str, data_dir: Path = ROOT / "data", answer_dir: Path = ROOT / "evaluation" / "answer_keys"):
    folder = data_dir / "scenarios" / scenario
    tickets = json.loads((folder / "tickets.json").read_text(encoding="utf-8"))
    logs = [json.loads(line) for line in (folder / "logs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    answer_key = json.loads((answer_dir / f"{scenario}.json").read_text(encoding="utf-8"))
    return tickets, logs, answer_key


def check_outage_finding(clusters: list[dict], incident: dict | None, tickets: list[dict], logs: list[dict], answer_key: dict):
    """The checkable result: the incident score of the full app, applied to the small workflow's output."""
    incident = incident or {}
    finding = IncidentFinding(declared=bool(clusters), ticket_ids=sorted({i for c in clusters for i in c["ticket_ids"]}),
                              cited_log_ids=incident.get("cited_log_ids", []), causal_deploy_id=incident.get("causal_deploy_id"))
    return score_incident(finding, answer_key, {ticket["id"] for ticket in tickets}, logs)


def describe_check(score) -> dict:
    return {"passed": score.passed, "ticket_recall": score.ticket_recall, "ticket_precision": score.ticket_precision,
            "missed_ticket_ids": score.missed_ticket_ids, "extra_ticket_ids": score.extra_ticket_ids,
            "invented_log_ids": score.invented_log_ids, "cause_correct": score.cause_correct, "reasons": score.reasons}


def traced_outcome(row: "ComparisonRow"):
    """The row seen as the outcome a tracer records at the end of a run."""
    from types import SimpleNamespace
    return SimpleNamespace(status=row.status, passed=row.success, calls_used=row.model_calls, call_limit=row.call_limit,
                           total_tokens=row.total_tokens, cost=row.cost, reason=row.reason)


def describe_finding(clusters: list[dict], incident: dict | None) -> dict | None:
    if not clusters:
        return None
    incident = incident or {}
    return {"ticket_ids": clusters[0]["ticket_ids"], "symptom": clusters[0]["symptom"],
            "root_cause_service": incident.get("root_cause_service"), "root_cause_code": incident.get("root_cause_code"),
            "causal_deploy_id": incident.get("causal_deploy_id"), "cited_log_ids": incident.get("cited_log_ids", [])}
