"""Checks a customer reply against the company's reply rules."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    id: str
    title: str
    type: str  # forbidden_pattern, required_pattern or max_words
    pattern: str | None = None
    max_words: int | None = None
    applies_to: str = "all"  # "all" or "incident"


@dataclass(frozen=True)
class Violation:
    rule_id: str
    message: str
    matched_text: str | None = None


def check_reply(reply_text: str, rules: list[Rule], is_incident_ticket: bool) -> list[Violation]:
    """Return every rule the reply breaks (an empty list means the reply is fine)."""
    raise NotImplementedError
