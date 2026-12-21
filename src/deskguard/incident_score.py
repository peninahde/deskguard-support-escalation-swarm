"""Scores the swarm's incident finding against the planted truth in the answer key."""

from dataclasses import dataclass, field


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


def score_incident(finding: IncidentFinding, answer_key: dict, known_ticket_ids: set[str], logs: list[dict]) -> IncidentScore:
    """Compare the finding with the answer key and explain every reason it fails."""
    raise NotImplementedError
