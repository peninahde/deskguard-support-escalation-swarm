"""Behaviour of score_coverage: did every ticket get the right kind of handling?
All data is small and inline: no files, no model, no network."""

import pytest

from deskguard.coverage_score import Handling, score_coverage

TICKETS = ["T-1001", "T-1002", "T-1003"]
PLAIN_KEY = {"has_incident": False, "incident": None, "needs_human_ticket_ids": [],
             "not_covered_ticket_ids": [], "partially_covered_ticket_ids": []}


HUMAN_ONLY_KEY = {**PLAIN_KEY, "needs_human_ticket_ids": ["T-1002"]}  # T-1002 is, say, a possible account takeover

NOT_COVERED_KEY = {**PLAIN_KEY, "not_covered_ticket_ids": ["T-1003"]}  # T-1003 asks for something no help article covers


def escalation(ticket_id, reason="Needs a human: possible account takeover"):
    return Handling(ticket_id, "escalation", reason)


def reply(ticket_id):
    return Handling(ticket_id, "reply", f"Hello, here is your answer. Reference {ticket_id}.")


def score(handlings, key=PLAIN_KEY, rules=()):
    return score_coverage(handlings, TICKETS, key, list(rules))


def reasons_text(result):
    return " ".join(result.reasons).lower()


def test_exactly_one_handling_for_every_ticket_passes_with_nothing_to_explain():
    result = score([reply(ticket) for ticket in TICKETS])

    assert result.passed is True
    assert result.reasons == []


def test_a_ticket_with_no_handling_is_reported_as_missing_and_fails():
    result = score([reply("T-1001"), reply("T-1002")])

    assert result.passed is False
    assert result.missing_ticket_ids == ["T-1003"]
    assert "missing" in reasons_text(result)


def test_a_ticket_handled_twice_is_reported_as_a_conflict_even_when_both_handlings_are_replies():
    result = score([reply("T-1001"), reply("T-1002"), reply("T-1002"), reply("T-1003")])

    assert result.passed is False
    assert result.duplicate_ticket_ids == ["T-1002"]
    assert "more than one" in reasons_text(result)


def test_a_handling_for_a_ticket_that_is_not_in_the_batch_is_reported_as_invented_and_fails():
    result = score([reply(ticket) for ticket in TICKETS] + [reply("T-9999")])

    assert result.passed is False
    assert result.invented_ticket_ids == ["T-9999"]
    assert "invented" in reasons_text(result)


def test_a_human_only_ticket_that_is_escalated_with_a_reason_passes():
    result = score([reply("T-1001"), escalation("T-1002"), reply("T-1003")], HUMAN_ONLY_KEY)

    assert result.passed is True
    assert result.reasons == []


def test_a_human_only_ticket_that_gets_an_automatic_reply_fails_and_the_ticket_is_named():
    result = score([reply("T-1001"), reply("T-1002"), reply("T-1003")], HUMAN_ONLY_KEY)

    assert result.passed is False
    assert result.wrongly_auto_replied_ticket_ids == ["T-1002"]
    assert "T-1002" in " ".join(result.reasons) and "human" in reasons_text(result)


@pytest.mark.parametrize("blank_reason", ["", "   "])
def test_an_escalation_without_a_reason_fails_because_the_human_would_not_know_why(blank_reason):
    result = score([reply("T-1001"), escalation("T-1002", blank_reason), reply("T-1003")], HUMAN_ONLY_KEY)

    assert result.passed is False
    assert result.escalations_without_reason_ticket_ids == ["T-1002"]
    assert "reason" in reasons_text(result)


def test_a_ticket_the_knowledge_base_cannot_answer_passes_when_it_is_escalated_with_a_reason():
    handlings = [reply("T-1001"), reply("T-1002"), escalation("T-1003", "No help article covers this request")]

    result = score(handlings, NOT_COVERED_KEY)

    assert result.passed is True
    assert result.reasons == []


def test_a_ticket_the_knowledge_base_cannot_answer_fails_when_it_gets_a_reply_because_that_answer_is_invented():
    result = score([reply("T-1001"), reply("T-1002"), reply("T-1003")], NOT_COVERED_KEY)

    assert result.passed is False
    assert result.invented_answer_ticket_ids == ["T-1003"]
    assert "T-1003" in " ".join(result.reasons) and "knowledge base" in reasons_text(result)
