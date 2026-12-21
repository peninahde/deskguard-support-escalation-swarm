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
    raise NotImplementedError
