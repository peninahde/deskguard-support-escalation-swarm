"""Knowledge search on the real knowledge base, and the Knowledge Responder against a fake model (offline, deterministic)."""

import asyncio
import json

import httpx
import pytest

from deskguard.agents.knowledge_responder import make_knowledge_responder
from deskguard.call_budget import CallBudget
from deskguard.kb_search import KbIndex, load_articles
from deskguard.model_client import ModelClient

INDEX = KbIndex(load_articles())


@pytest.mark.parametrize("question, expected_first", [
    ("Can't remember my password. How do I reset it?", "kb-001"),
    ("I need the March invoice PDF for my accountant", "kb-003"),
    ("How do I export all my data?", "kb-008"),
    ("My payment failed and the card was declined", "kb-005"),
])
def test_real_questions_find_the_right_knowledge_article_first(question, expected_first):
    assert INDEX.search(question)[0].id == expected_first


def test_a_question_sharing_no_word_with_any_article_finds_nothing_and_only_the_top_matches_are_returned():
    assert INDEX.search("zzz qqq xylophone") == []
    assert len(INDEX.search("invoice payment refund card password", top_k=2)) == 2


class FakeModel(httpx.AsyncBaseTransport):
    """Answers every ticket with the scripted coverage (default: full, citing the first candidate article)."""

    def __init__(self, coverage="full", kb_id=None):
        self.coverage, self.kb_id, self.requests = coverage, kb_id, []

    async def handle_async_request(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        user_message = next(m["content"] for m in body["messages"] if m["role"] == "user")
        tickets = json.loads(user_message.split("(JSON):\n", 1)[1])
        results = [{"ticket_id": t["ticket_id"], "coverage": self.coverage,
                    "kb_id": self.kb_id or t["candidate_articles"][0]["id"], "answer_notes": "notes", "missing": ""} for t in tickets]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"results": results})}}], "usage": {}})


TICKETS = [
    {"id": "T-1", "customer": "Aisha Rahman", "subject": "Forgot password", "body": "How do I reset my password?"},
    {"id": "T-2", "customer": "Ben Okoye", "subject": "Hacked", "body": "Someone got into my account, reset everything"},
    {"id": "T-3", "customer": "Cara Lind", "subject": "Quantum widget", "body": "zzz qqq xylophone"},
]
TRIAGE = {"T-1": {"needs_human": False}, "T-2": {"needs_human": True}, "T-3": {"needs_human": False}}


def run_responder(model, tickets=TICKETS, triage=TRIAGE):
    budget = CallBudget(20)
    client = ModelClient("key", "test/model", budget, inner_async=model, retry_delay_seconds=0)
    agent = make_knowledge_responder(client, INDEX)

    async def scenario():
        try:
            return await agent({"tickets": tickets, "triage": triage})
        finally:
            await client.aclose()
    return asyncio.run(scenario())["kb_notes"], budget


def test_human_only_tickets_are_skipped_and_a_ticket_with_no_matching_article_is_none_without_asking_the_model():
    notes, budget = run_responder(FakeModel())

    assert set(notes) == {"T-1", "T-3"}
    assert notes["T-1"]["coverage"] == "full" and notes["T-1"]["kb_id"] == "kb-001"
    assert notes["T-3"]["coverage"] == "none" and budget.used == 1


def test_only_the_candidate_articles_are_sent_to_the_model_not_the_whole_knowledge_base():
    model = FakeModel()

    run_responder(model)

    sent = json.dumps(model.requests[0])
    assert "kb-001" in sent and "kb-006" not in sent and "Aisha" not in sent


def test_an_article_the_model_was_never_offered_cannot_be_cited_so_coverage_falls_back_to_none():
    notes, _ = run_responder(FakeModel(coverage="full", kb_id="kb-006"))

    assert notes["T-1"]["coverage"] == "none" and notes["T-1"]["kb_id"] is None
    assert "not offered" in notes["T-1"]["missing"]
