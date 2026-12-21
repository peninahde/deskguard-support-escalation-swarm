"""Behaviour of judge_run: one verdict from the incident score and the reply coverage score.
The scores are built inline: no files, no model, no network."""

import pytest

from deskguard.coverage_score import CoverageScore
from deskguard.incident_score import IncidentScore
from deskguard.task_verdict import judge_run

PASSING_INCIDENT = IncidentScore(passed=True, ticket_recall=1.0, ticket_precision=1.0, cause_correct=True)
FAILING_INCIDENT = IncidentScore(passed=False, ticket_recall=0.5, ticket_precision=1.0,
                                 reasons=["Ticket recall 50% is below the 80% needed", "The causal deploy was not named correctly"])
PASSING_COVERAGE = CoverageScore(passed=True)
FAILING_COVERAGE = CoverageScore(passed=False, reasons=["Tickets with no handling are missing: ['T-1003']"])


def test_when_both_scores_pass_the_run_completed_successfully_with_nothing_to_explain():
    verdict = judge_run(PASSING_INCIDENT, PASSING_COVERAGE)

    assert verdict.passed is True
    assert verdict.status == "completed"
    assert verdict.reasons == []


def test_when_only_the_incident_score_fails_the_run_failed_and_its_reasons_are_labelled_incident():
    verdict = judge_run(FAILING_INCIDENT, PASSING_COVERAGE)

    assert verdict.passed is False
    assert verdict.status == "failed"
    assert verdict.reasons == [f"Incident: {reason}" for reason in FAILING_INCIDENT.reasons]


def test_when_only_the_coverage_score_fails_the_run_failed_and_its_reasons_are_labelled_replies():
    verdict = judge_run(PASSING_INCIDENT, FAILING_COVERAGE)

    assert verdict.passed is False
    assert verdict.status == "failed"
    assert verdict.reasons == [f"Replies: {reason}" for reason in FAILING_COVERAGE.reasons]


def test_when_both_scores_fail_every_reason_is_kept_with_the_incident_reasons_first_and_both_scores_are_attached():
    verdict = judge_run(FAILING_INCIDENT, FAILING_COVERAGE)

    assert verdict.passed is False
    assert verdict.reasons == ([f"Incident: {reason}" for reason in FAILING_INCIDENT.reasons]
                               + [f"Replies: {reason}" for reason in FAILING_COVERAGE.reasons])
    assert verdict.incident is FAILING_INCIDENT and verdict.coverage is FAILING_COVERAGE


def reasons_text(verdict):
    return " ".join(verdict.reasons).lower()


@pytest.mark.parametrize("incident, coverage, missing_result", [
    (None, PASSING_COVERAGE, "incident"),
    (PASSING_INCIDENT, None, "repl"),
])
def test_a_missing_score_means_the_run_stopped_unfinished_and_the_reason_names_the_missing_result(
        incident, coverage, missing_result):
    verdict = judge_run(incident, coverage)

    assert verdict.passed is False
    assert verdict.status == "stopped"
    assert missing_result in reasons_text(verdict) and "missing" in reasons_text(verdict)


def test_a_run_with_no_scores_at_all_is_stopped_and_never_a_success():
    verdict = judge_run(None, None)

    assert verdict.passed is False
    assert verdict.status == "stopped"
    assert verdict.incident is None and verdict.coverage is None


def test_the_reason_the_run_stopped_is_given_in_the_verdict():
    verdict = judge_run(None, None, stop_reason="model-call limit of 25 reached")

    assert "model-call limit of 25 reached" in " ".join(verdict.reasons)


def test_a_stopped_run_without_a_stop_reason_still_gets_a_generic_explanation():
    verdict = judge_run(None, None)

    assert "before producing a result" in reasons_text(verdict)


def test_a_score_that_does_exist_is_still_judged_and_attached_when_the_other_one_is_missing():
    verdict = judge_run(FAILING_INCIDENT, None)

    assert verdict.status == "stopped"
    assert verdict.incident is FAILING_INCIDENT
    assert f"Incident: {FAILING_INCIDENT.reasons[0]}" in verdict.reasons


def test_a_stop_reason_does_not_change_the_outcome_when_both_scores_exist_because_the_work_was_finished_and_judged():
    verdict = judge_run(PASSING_INCIDENT, PASSING_COVERAGE, stop_reason="model-call limit of 25 reached")

    assert verdict.passed is True
    assert verdict.status == "completed"
