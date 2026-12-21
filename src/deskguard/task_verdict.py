"""Combines the incident score and the reply coverage score into one verdict on the whole run."""

from dataclasses import dataclass, field

from deskguard.coverage_score import CoverageScore
from deskguard.incident_score import IncidentScore


@dataclass(frozen=True)
class TaskVerdict:
    passed: bool
    status: str  # "completed", "failed" or "stopped"
    reasons: list[str] = field(default_factory=list)
    incident: IncidentScore | None = None
    coverage: CoverageScore | None = None


def judge_run(incident: IncidentScore | None, coverage: CoverageScore | None, stop_reason: str | None = None) -> TaskVerdict:
    """A run only succeeds when both scores pass; a missing score means the run stopped unfinished."""
    reasons = []
    if incident is not None:
        reasons += [f"Incident: {reason}" for reason in incident.reasons]
    if coverage is not None:
        reasons += [f"Replies: {reason}" for reason in coverage.reasons]

    if incident is None or coverage is None:
        if incident is None:
            reasons.append("Incident result is missing")
        if coverage is None:
            reasons.append("Replies result is missing")
        reasons.append(f"The run stopped: {stop_reason}" if stop_reason else "The run ended before producing a result")
        return TaskVerdict(passed=False, status="stopped", reasons=reasons, incident=incident, coverage=coverage)

    passed = incident.passed and coverage.passed
    return TaskVerdict(passed=passed, status="completed" if passed else "failed", reasons=reasons,
                       incident=incident, coverage=coverage)
