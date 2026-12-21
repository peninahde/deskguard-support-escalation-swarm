"""Checks a customer reply against the company's reply rules."""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml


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


class PolicyFileError(ValueError):
    """A rule in the policies file is unusable; the message names the rule."""


def load_rules(path: Path) -> list[Rule]:
    """Read the rules from a YAML file, refusing to load if any rule is broken."""
    rules = []
    for entry in yaml.safe_load(Path(path).read_text(encoding="utf-8")):
        rule = Rule(id=entry["id"], title=entry["title"], type=entry["type"], pattern=entry.get("pattern"),
                    max_words=entry.get("max_words"), applies_to=entry.get("applies_to", "all"))
        if rule.type in ("forbidden_pattern", "required_pattern"):
            if not rule.pattern:
                raise PolicyFileError(f"Rule {rule.id}: a {rule.type} rule needs a pattern")
            try:
                re.compile(rule.pattern)
            except re.error as problem:
                raise PolicyFileError(f"Rule {rule.id}: invalid pattern ({problem})") from problem
        elif rule.type == "max_words":
            if rule.max_words is None:
                raise PolicyFileError(f"Rule {rule.id}: a max_words rule needs max_words")
        else:
            raise PolicyFileError(f"Rule {rule.id}: unknown rule type '{rule.type}'")
        rules.append(rule)
    return rules


def check_reply(reply_text: str, rules: list[Rule], is_incident_ticket: bool) -> list[Violation]:
    """Return every rule the reply breaks (an empty list means the reply is fine)."""
    if not reply_text.strip():
        return [Violation("EMPTY_REPLY", "The reply is empty")]

    violations = []
    for rule in rules:
        if rule.applies_to == "incident" and not is_incident_ticket:
            continue
        if rule.type == "forbidden_pattern":
            found = re.search(rule.pattern, reply_text)
            if found:
                violations.append(Violation(rule.id, f"{rule.title}: found '{found.group()}'", found.group()))
        elif rule.type == "required_pattern":
            if not re.search(rule.pattern, reply_text):
                violations.append(Violation(rule.id, f"{rule.title}: missing from the reply"))
        elif rule.type == "max_words":
            word_count = len(reply_text.split())
            if word_count > rule.max_words:
                violations.append(Violation(rule.id, f"{rule.title}: {word_count} words, the limit is {rule.max_words}"))
    return violations
