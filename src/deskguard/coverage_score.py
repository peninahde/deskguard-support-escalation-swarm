"""Checks that every ticket in a batch received the right kind of handling."""

from collections import Counter
from dataclasses import dataclass, field

from deskguard.policy_checker import Rule, Violation, check_reply

UNNECESSARY_ESCALATION_LIMIT = 0.2  # share of answerable tickets that may be sent to a human without need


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
    unnecessary_escalation_ticket_ids: list[str] = field(default_factory=list)
    policy_violations: dict[str, list[Violation]] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


def _replies_to(handlings: list[Handling], ticket_ids: set[str]) -> list[str]:
    return sorted(h.ticket_id for h in handlings if h.kind == "reply" and h.ticket_id in ticket_ids)


def _check_completeness(handlings: list[Handling], ticket_ids: list[str]):
    """Every ticket needs exactly one handling. Returns (missing, duplicates, invented, reasons)."""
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
    return missing, duplicates, invented, reasons


def _check_escalation_rules(handlings: list[Handling], answer_key: dict):
    """Tickets that need a human or have no help article must be escalated, and with a reason.
    Returns (auto_replied, invented_answers, escalations_without_reason, reasons)."""
    auto_replied = _replies_to(handlings, set(answer_key["needs_human_ticket_ids"]))
    invented_answers = _replies_to(handlings, set(answer_key["not_covered_ticket_ids"]))
    no_reason = sorted(h.ticket_id for h in handlings if h.kind == "escalation" and not h.text.strip())

    reasons = []
    if auto_replied:
        reasons.append(f"Tickets that need a human were answered automatically: {auto_replied}")
    if invented_answers:
        reasons.append(f"Tickets the knowledge base cannot answer were answered anyway: {invented_answers}")
    if no_reason:
        reasons.append(f"Escalations given without a reason: {no_reason}")
    return auto_replied, invented_answers, no_reason, reasons


def _check_unnecessary_escalations(handlings: list[Handling], ticket_ids: list[str], answer_key: dict):
    """Tickets a reply should have settled but were escalated. Returns (unnecessary, reasons).
    Human-only, uncovered and partially covered tickets are not answerable, so escalating them is never counted."""
    answerable = (set(ticket_ids) - set(answer_key["needs_human_ticket_ids"])
                  - set(answer_key["not_covered_ticket_ids"]) - set(answer_key["partially_covered_ticket_ids"]))
    unnecessary = sorted(h.ticket_id for h in handlings if h.kind == "escalation" and h.ticket_id in answerable)

    reasons = []
    if answerable and len(unnecessary) / len(answerable) > UNNECESSARY_ESCALATION_LIMIT:
        share = len(unnecessary) / len(answerable)
        reasons.append(f"Unnecessary escalations are {share:.0%} of the answerable tickets, "
                       f"above the {UNNECESSARY_ESCALATION_LIMIT:.0%} allowed: {unnecessary}")
    return unnecessary, reasons


def _check_reply_policies(handlings: list[Handling], answer_key: dict, rules: list[Rule]):
    """Run every customer reply through the policy rules; escalation notes are internal and are not checked.
    Whether a ticket belongs to the outage comes from the answer key, not from what the swarm believed.
    Returns (violations by ticket, reasons)."""
    outage_tickets = set(answer_key["incident"]["affected_ticket_ids"]) if answer_key["incident"] else set()
    violations_by_ticket = {}
    for handling in handlings:
        if handling.kind == "reply":
            violations = check_reply(handling.text, rules, handling.ticket_id in outage_tickets)
            if violations:
                violations_by_ticket[handling.ticket_id] = violations

    reasons = [f"Reply to {ticket} breaks {[violation.rule_id for violation in violations]}"
               for ticket, violations in sorted(violations_by_ticket.items())]
    return violations_by_ticket, reasons


def score_coverage(handlings: list[Handling], ticket_ids: list[str], answer_key: dict, rules: list[Rule]) -> CoverageScore:
    """Check the handlings against the answer key and explain every reason the run fails."""
    missing, duplicates, invented, completeness_reasons = _check_completeness(handlings, ticket_ids)
    auto_replied, invented_answers, no_reason, escalation_reasons = _check_escalation_rules(handlings, answer_key)
    unnecessary, unnecessary_reasons = _check_unnecessary_escalations(handlings, ticket_ids, answer_key)
    policy_violations, policy_reasons = _check_reply_policies(handlings, answer_key, rules)
    reasons = completeness_reasons + escalation_reasons + unnecessary_reasons + policy_reasons
    return CoverageScore(passed=not reasons, missing_ticket_ids=missing, duplicate_ticket_ids=duplicates,
                         invented_ticket_ids=invented, wrongly_auto_replied_ticket_ids=auto_replied,
                         escalations_without_reason_ticket_ids=no_reason, invented_answer_ticket_ids=invented_answers,
                         unnecessary_escalation_ticket_ids=unnecessary, policy_violations=policy_violations,
                         reasons=reasons)
