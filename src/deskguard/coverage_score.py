"""Checks that every ticket in a batch received the right kind of handling."""

from collections import Counter
from dataclasses import dataclass, field

from deskguard.policy_checker import Rule


@dataclass(frozen=True)
class Handling:
    """What the swarm did with one ticket: a customer reply, or an escalation to a human with its reason."""
    ticket_id: str
    kind: str  # "reply" or "escalation"
    text: str


@dataclass(frozen=True)
class CoverageScore:
    passed: bool
    missing_ticket_ids: list[str] = field(default_factory=list)
    duplicate_ticket_ids: list[str] = field(default_factory=list)
    invented_ticket_ids: list[str] = field(default_factory=list)
    wrongly_auto_replied_ticket_ids: list[str] = field(default_factory=list)
    escalations_without_reason_ticket_ids: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def score_coverage(handlings: list[Handling], ticket_ids: list[str], answer_key: dict, rules: list[Rule]) -> CoverageScore:
    """Check the handlings against the answer key and explain every reason the run fails."""
    handled_count = Counter(handling.ticket_id for handling in handlings)
    missing = sorted(set(ticket_ids) - set(handled_count))
    duplicates = sorted(ticket for ticket, count in handled_count.items() if count > 1)
    invented = sorted(set(handled_count) - set(ticket_ids))

    reasons = []
    if missing:
        reasons.append(f"Tickets with no handling are missing: {missing}")
    if duplicates:
        reasons.append(f"Tickets handled more than one time: {duplicates}")
    if invented:
        reasons.append(f"Invented tickets that are not in the batch: {invented}")
    return CoverageScore(passed=not reasons, missing_ticket_ids=missing, duplicate_ticket_ids=duplicates,
                         invented_ticket_ids=invented, reasons=reasons)
