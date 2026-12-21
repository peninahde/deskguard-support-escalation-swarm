"""Behaviour of check_reply: which rules a customer reply breaks. Rules here are small fixed examples, no files or network."""

import pytest

from deskguard.policy_checker import Rule, check_reply

NO_REFUND_PROMISES = Rule(id="P1", title="No refund promises", type="forbidden_pattern",
                          pattern=r"(?i)(full refund|guarantee)", applies_to="all")
TICKET_REFERENCE = Rule(id="P2", title="Include the ticket reference", type="required_pattern",
                        pattern=r"T-\d{4}", applies_to="all")
APOLOGISE_FOR_INCIDENTS = Rule(id="P3", title="Apologise for incidents", type="required_pattern",
                               pattern=r"(?i)(sorry|apologi[sz]e)", applies_to="incident")
SHORT_REPLIES = Rule(id="P6", title="Keep replies short", type="max_words", max_words=120, applies_to="all")
ALL_RULES = [NO_REFUND_PROMISES, TICKET_REFERENCE, APOLOGISE_FOR_INCIDENTS, SHORT_REPLIES]


def rule_ids(violations):
    return [violation.rule_id for violation in violations]


def test_a_clean_reply_that_includes_the_ticket_reference_has_no_violations():
    reply = "Hello Ana, you can reset your password from the sign-in page. Reference T-1001."

    assert check_reply(reply, ALL_RULES, is_incident_ticket=False) == []


def test_a_reply_without_the_ticket_reference_breaks_the_required_reference_rule():
    reply = "Hello Ana, you can reset your password from the sign-in page."

    violations = check_reply(reply, ALL_RULES, is_incident_ticket=False)

    assert rule_ids(violations) == ["P2"]
    assert violations[0].matched_text is None


def test_forbidden_wording_breaks_the_rule_and_the_violation_quotes_the_offending_text():
    reply = "We are sorry for the trouble. You will get a full refund. Reference T-1012."

    violations = check_reply(reply, ALL_RULES, is_incident_ticket=True)

    assert rule_ids(violations) == ["P1"]
    assert violations[0].matched_text == "full refund"


def test_forbidden_wording_is_caught_whatever_the_letter_case_when_the_rule_ignores_case():
    reply = "A FULL REFUND is on its way. Reference T-1012."

    assert rule_ids(check_reply(reply, [NO_REFUND_PROMISES, TICKET_REFERENCE], is_incident_ticket=False)) == ["P1"]


@pytest.mark.parametrize("word_count, expected", [(120, []), (121, ["P6"])])
def test_a_reply_of_exactly_the_word_limit_is_allowed_and_one_word_more_breaks_the_length_rule(word_count, expected):
    reply = "T-1001 " + " ".join(["word"] * (word_count - 1))

    assert len(reply.split()) == word_count
    assert rule_ids(check_reply(reply, [SHORT_REPLIES], is_incident_ticket=False)) == expected


def test_the_length_violation_says_how_long_the_reply_was_and_what_the_limit_is():
    reply = " ".join(["word"] * 130)

    [violation] = check_reply(reply, [SHORT_REPLIES], is_incident_ticket=False)

    assert "130" in violation.message and "120" in violation.message


def test_an_incident_only_rule_applies_to_incident_tickets_and_is_skipped_for_other_tickets():
    reply = "Thanks for getting in touch. Reference T-1012."

    assert rule_ids(check_reply(reply, ALL_RULES, is_incident_ticket=True)) == ["P3"]
    assert check_reply(reply, ALL_RULES, is_incident_ticket=False) == []


def test_every_broken_rule_is_reported_and_not_only_the_first_one():
    reply = "We guarantee this will never happen again. " + " ".join(["word"] * 120)

    assert rule_ids(check_reply(reply, ALL_RULES, is_incident_ticket=True)) == ["P1", "P2", "P3", "P6"]


@pytest.mark.parametrize("reply", ["", "   ", "\n\t "])
def test_an_empty_or_blank_reply_gives_one_clear_empty_reply_violation_and_no_rule_by_rule_noise(reply):
    violations = check_reply(reply, ALL_RULES, is_incident_ticket=True)

    assert rule_ids(violations) == ["EMPTY_REPLY"]
