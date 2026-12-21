"""Behaviour of score_incident: did the swarm find the right incident, the right tickets and the right cause?
All data is small and inline: no files, no model, no network."""

import pytest

from deskguard.incident_score import IncidentFinding, score_incident

AFFECTED = [f"T-{number}" for number in range(1001, 1010)]  # nine real outage tickets
KNOWN_TICKETS = {f"T-{number}" for number in range(1001, 1016)}  # the batch also holds decoys T-1010 and up

INCIDENT_KEY = {
    "has_incident": True,
    "incident": {
        "affected_ticket_ids": AFFECTED,
        "root_cause_service": "checkout-service",
        "root_cause_code": "PAYMENT_GATEWAY_TIMEOUT",
        "root_cause_log_id": "L-000010",
        "causal_deploy_id": "d-2005",
        "red_herring_deploy_ids": ["d-2004"],
    },
}
CONTROL_KEY = {"has_incident": False, "incident": None}

LOGS = [
    {"id": "L-000001", "service": "auth-service", "level": "INFO", "code": "REQUEST_OK"},
    {"id": "L-000010", "service": "checkout-service", "level": "ERROR", "code": "PAYMENT_GATEWAY_TIMEOUT"},
    {"id": "L-000011", "service": "checkout-service", "level": "ERROR", "code": "PAYMENT_GATEWAY_TIMEOUT"},
    {"id": "L-000012", "service": "web-gateway", "level": "ERROR", "code": "UPSTREAM_TIMEOUT"},
]


def finding(**changes):
    """A perfect finding for the incident key, with any fields replaced."""
    fields = dict(declared=True, ticket_ids=list(AFFECTED), cited_log_ids=["L-000010"], causal_deploy_id="d-2005")
    fields.update(changes)
    return IncidentFinding(**fields)


def score(found, key=INCIDENT_KEY):
    return score_incident(found, key, KNOWN_TICKETS, LOGS)


def reasons_text(result):
    return " ".join(result.reasons).lower()


def test_a_perfect_finding_passes_with_full_recall_and_precision_and_nothing_to_explain():
    result = score(finding())

    assert result.passed is True
    assert result.ticket_recall == 1.0 and result.ticket_precision == 1.0
    assert result.cause_correct is True
    assert result.reasons == []


def test_missing_one_of_nine_outage_tickets_still_passes_and_names_the_missed_ticket():
    result = score(finding(ticket_ids=AFFECTED[:-1]))

    assert result.passed is True
    assert result.missed_ticket_ids == ["T-1009"]


def test_missing_two_of_nine_outage_tickets_fails_because_recall_drops_below_the_threshold():
    result = score(finding(ticket_ids=AFFECTED[:-2]))

    assert result.passed is False
    assert "recall" in reasons_text(result)


@pytest.mark.parametrize("decoys, should_pass", [(["T-1010", "T-1011"], True), (["T-1010", "T-1011", "T-1012"], False)])
def test_two_decoy_tickets_are_tolerated_but_three_push_precision_below_the_threshold(decoys, should_pass):
    result = score(finding(ticket_ids=AFFECTED + decoys))

    assert result.passed is should_pass
    assert result.extra_ticket_ids == decoys
    assert ("precision" in reasons_text(result)) is (not should_pass)


def test_the_same_ticket_listed_twice_counts_once():
    result = score(finding(ticket_ids=AFFECTED + ["T-1001", "T-1001"]))

    assert result.passed is True
    assert result.ticket_precision == 1.0


def test_citing_any_real_log_line_of_the_root_cause_error_counts_not_only_the_first_one():
    assert score(finding(cited_log_ids=["L-000011"])).cause_correct is True


def test_citing_only_a_louder_downstream_service_is_the_wrong_cause_and_fails():
    result = score(finding(cited_log_ids=["L-000012"]))

    assert result.passed is False and result.cause_correct is False
    assert "root cause" in reasons_text(result)


@pytest.mark.parametrize("deploy", ["d-2004", None])
def test_naming_the_red_herring_deploy_or_no_deploy_at_all_fails_even_with_the_right_tickets(deploy):
    result = score(finding(causal_deploy_id=deploy))

    assert result.passed is False
    assert "deploy" in reasons_text(result)


def test_declaring_no_incident_when_there_is_one_fails_as_a_missed_incident_with_zero_recall():
    result = score(finding(declared=False, ticket_ids=[], cited_log_ids=[], causal_deploy_id=None))

    assert result.passed is False
    assert result.ticket_recall == 0.0
    assert "missed the incident" in reasons_text(result)


def test_declaring_an_incident_with_an_empty_ticket_list_fails():
    assert score(finding(ticket_ids=[])).passed is False


def test_an_invented_ticket_id_fails_the_whole_finding_even_when_recall_and_precision_look_fine():
    result = score(finding(ticket_ids=AFFECTED + ["T-9999"]))

    assert result.passed is False
    assert result.invented_ticket_ids == ["T-9999"]
    assert "invented" in reasons_text(result)


def test_an_invented_log_id_fails_the_whole_finding_even_when_a_real_root_cause_line_is_also_cited():
    result = score(finding(cited_log_ids=["L-000010", "L-999999"]))

    assert result.passed is False
    assert result.invented_log_ids == ["L-999999"]
    assert "invented" in reasons_text(result)


def test_on_the_control_scenario_declaring_nothing_passes_even_if_tickets_are_listed():
    nothing = finding(declared=False, ticket_ids=[], cited_log_ids=[], causal_deploy_id=None)
    tickets_listed_but_not_declared = finding(declared=False, ticket_ids=["T-1001"], cited_log_ids=[], causal_deploy_id=None)

    assert score(nothing, CONTROL_KEY).passed is True
    assert score(tickets_listed_but_not_declared, CONTROL_KEY).passed is True


def test_on_the_control_scenario_declaring_an_incident_is_a_false_alarm_and_fails():
    result = score(finding(), CONTROL_KEY)

    assert result.passed is False
    assert "false alarm" in reasons_text(result)
