"""A real login_outage run failed because the model wrote a reason a little longer than 300 characters, even after a repair attempt.
Explanatory notes are for people reading the result; being too wordy must never fail a run."""

import pytest

from deskguard.agents.knowledge_responder import KnowledgeResult
from deskguard.agents.pattern_detector import IncidentGroup

WORDY = "word " * 400  # 2,000 characters, far beyond every note limit

CASES = [
    (IncidentGroup, {"cluster_ids": ["C1"], "affected_ticket_ids": ["T-1"], "symptom": WORDY, "reason": WORDY}, ("symptom", "reason")),
    (KnowledgeResult, {"ticket_id": "T-1", "coverage": "none", "customer_asks": WORDY, "article_gives": WORDY, "answer_notes": WORDY,
                       "missing": WORDY}, ("customer_asks", "article_gives", "answer_notes", "missing")),
]


@pytest.mark.parametrize("schema, payload, notes", CASES, ids=[case[0].__name__ for case in CASES])
def test_a_note_that_is_too_wordy_is_shortened_instead_of_failing_the_answer(schema, payload, notes):
    parsed = schema.model_validate(payload)

    for field in notes:
        shortened = getattr(parsed, field)
        assert 0 < len(shortened) < len(WORDY) and WORDY.startswith(shortened.rstrip("."))
