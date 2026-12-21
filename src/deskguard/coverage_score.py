"""Checks that every ticket in a batch received the right kind of handling."""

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
    reasons: list[str] = field(default_factory=list)


def score_coverage(handlings: list[Handling], ticket_ids: list[str], answer_key: dict, rules: list[Rule]) -> CoverageScore:
    """Check the handlings against the answer key and explain every reason the run fails."""
    raise NotImplementedError
