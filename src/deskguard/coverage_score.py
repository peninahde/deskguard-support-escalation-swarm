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
    invented_answer_ticket_ids: list[str] = field(default_factory=list)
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

    needs_human = set(answer_key["needs_human_ticket_ids"])
    auto_replied = sorted(h.ticket_id for h in handlings if h.kind == "reply" and h.ticket_id in needs_human)
    no_reason = sorted(h.ticket_id for h in handlings if h.kind == "escalation" and not h.text.strip())
    not_covered = set(answer_key["not_covered_ticket_ids"])
    invented_answers = sorted(h.ticket_id for h in handlings if h.kind == "reply" and h.ticket_id in not_covered)
    if auto_replied:
        reasons.append(f"Tickets that need a human were answered automatically: {auto_replied}")
    if invented_answers:
        reasons.append(f"Tickets the knowledge base cannot answer were answered anyway: {invented_answers}")
    if no_reason:
        reasons.append(f"Escalations given without a reason: {no_reason}")
    return CoverageScore(passed=not reasons, missing_ticket_ids=missing, duplicate_ticket_ids=duplicates,
                         invented_ticket_ids=invented, wrongly_auto_replied_ticket_ids=auto_replied,
                         escalations_without_reason_ticket_ids=no_reason, invented_answer_ticket_ids=invented_answers,
                         reasons=reasons)
