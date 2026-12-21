"""Scores the swarm's incident finding against the planted truth in the answer key."""

from dataclasses import dataclass, field

RECALL_THRESHOLD = 0.8  # share of the real outage tickets the swarm must find
PRECISION_THRESHOLD = 0.8  # share of the tickets it names that must really belong to the outage


@dataclass(frozen=True)
class IncidentFinding:
    """What the swarm concluded about the ticket batch."""
    declared: bool
    ticket_ids: list[str]
    cited_log_ids: list[str]
    causal_deploy_id: str | None


@dataclass(frozen=True)
class IncidentScore:
    passed: bool
    ticket_recall: float | None
    ticket_precision: float | None
    missed_ticket_ids: list[str] = field(default_factory=list)
    extra_ticket_ids: list[str] = field(default_factory=list)
    invented_ticket_ids: list[str] = field(default_factory=list)
    invented_log_ids: list[str] = field(default_factory=list)
    cause_correct: bool = False
    reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _TicketCheck:
    recall: float
    precision: float
    missed: list[str]
    extra: list[str]
    invented: list[str]
    reasons: list[str]


@dataclass(frozen=True)
class _CauseCheck:
    correct: bool
    invented_logs: list[str]
    reasons: list[str]


def _score_without_incident(finding: IncidentFinding) -> IncidentScore:
    """The control scenario: the only way to fail is to declare an incident that does not exist."""
    reasons = ["False alarm: an incident was declared but the batch has none"] if finding.declared else []
    return IncidentScore(passed=not reasons, ticket_recall=None, ticket_precision=None, reasons=reasons)


def _score_missed_incident(planted: dict) -> IncidentScore:
    return IncidentScore(passed=False, ticket_recall=0.0, ticket_precision=None,
                         missed_ticket_ids=sorted(planted["affected_ticket_ids"]),
                         reasons=["Missed the incident: no incident was declared"])


def _check_tickets(finding: IncidentFinding, planted: dict, known_ticket_ids: set[str]) -> _TicketCheck:
    expected = set(planted["affected_ticket_ids"])
    named = set(finding.ticket_ids)
    real_named = named & known_ticket_ids
    found = real_named & expected
    recall = len(found) / len(expected)
    precision = len(found) / len(real_named) if real_named else 0.0
    missed, extra = sorted(expected - real_named), sorted(real_named - expected)
    invented = sorted(named - known_ticket_ids)

    reasons = []
    if recall < RECALL_THRESHOLD:
        reasons.append(f"Ticket recall {recall:.0%} is below the {RECALL_THRESHOLD:.0%} needed; missed {missed}")
    if precision < PRECISION_THRESHOLD:
        reasons.append(f"Ticket precision {precision:.0%} is below the {PRECISION_THRESHOLD:.0%} needed; extra {extra}")
    if invented:
        reasons.append(f"Invented ticket IDs that are not in the batch: {invented}")
    return _TicketCheck(recall, precision, missed, extra, invented, reasons)


def _check_cause(finding: IncidentFinding, planted: dict, logs: list[dict]) -> _CauseCheck:
    logs_by_id = {line["id"]: line for line in logs}
    cited = set(finding.cited_log_ids)
    invented_logs = sorted(cited - set(logs_by_id))
    shows_root_cause = any(
        logs_by_id[log_id]["service"] == planted["root_cause_service"] and logs_by_id[log_id]["code"] == planted["root_cause_code"]
        for log_id in cited if log_id in logs_by_id)
    names_causal_deploy = finding.causal_deploy_id == planted["causal_deploy_id"]

    reasons = []
    if invented_logs:
        reasons.append(f"Invented log IDs that are not in the logs: {invented_logs}")
    if not shows_root_cause:
        reasons.append(f"No cited log line shows the root cause ({planted['root_cause_service']} {planted['root_cause_code']})")
    if not names_causal_deploy:
        reasons.append(f"The causal deploy was not named correctly (named {finding.causal_deploy_id})")
    return _CauseCheck(shows_root_cause and names_causal_deploy, invented_logs, reasons)


def score_incident(finding: IncidentFinding, answer_key: dict, known_ticket_ids: set[str], logs: list[dict]) -> IncidentScore:
    """Compare the finding with the answer key and explain every reason it fails."""
    if not answer_key["has_incident"]:
        return _score_without_incident(finding)
    planted = answer_key["incident"]
    if not finding.declared:
        return _score_missed_incident(planted)

    tickets = _check_tickets(finding, planted, known_ticket_ids)
    cause = _check_cause(finding, planted, logs)
    reasons = tickets.reasons + cause.reasons
    return IncidentScore(passed=not reasons, ticket_recall=tickets.recall, ticket_precision=tickets.precision,
                         missed_ticket_ids=tickets.missed, extra_ticket_ids=tickets.extra,
                         invented_ticket_ids=tickets.invented, invented_log_ids=cause.invented_logs,
                         cause_correct=cause.correct, reasons=reasons)
