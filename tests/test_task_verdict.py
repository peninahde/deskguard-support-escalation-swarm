"""Behaviour of judge_run: one verdict from the incident score and the reply coverage score.
The scores are built inline: no files, no model, no network."""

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
