"""The Critic's call-saving behaviour: unchanged approved drafts are not reviewed again, and the reviewer writes its assessment first."""

import asyncio
import json
from pathlib import Path

import httpx

from deskguard.agents.critic import ReviewItem, make_critic
from deskguard.call_budget import CallBudget
from deskguard.model_client import ModelClient
from deskguard.policy_checker import load_rules

RULES = load_rules(Path(__file__).resolve().parent.parent / "data" / "policies.yaml")


class Reviewer(httpx.AsyncBaseTransport):
    def __init__(self):
        self.reviewed = []

    async def handle_async_request(self, request):
        body = json.loads(request.content)
        user = next(m["content"] for m in body["messages"] if m["role"] == "user")
        items = json.loads(user.split("(JSON):\n", 1)[1])
        self.reviewed.append([i["ticket_id"] for i in items])
        reviews = [{"ticket_id": i["ticket_id"], "ok": i["ticket_id"] != "T-2", "problem": "" if i["ticket_id"] != "T-2" else "Fix it"} for i in items]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"reviews": reviews})}}], "usage": {}})


def draft(ticket_id, text="Hello, here is the answer. Ticket T-1001."):
    return {"kind": "reply", "text": text, "basis": "kb:kb-001"}


def critique(model, state):
    client = ModelClient("key", "test/model", CallBudget(20), inner_async=model, retry_delay_seconds=0)

    async def scenario():
        try:
            return await make_critic(client, RULES)(state)
        finally:
            await client.aclose()
    return asyncio.run(scenario())


def base_state(drafts, **extra):
    return {"tickets": [{"id": i, "subject": "s", "body": "b"} for i in drafts], "drafts": drafts, "kb_notes": {}, **extra}


def test_a_draft_approved_in_an_earlier_round_and_not_rewritten_is_not_reviewed_again_but_a_rewritten_one_is():
    model = Reviewer()
    first = critique(model, base_state({"T-1": draft("T-1"), "T-2": draft("T-2")}))
    assert model.reviewed == [["T-1", "T-2"]] and first["critic_verdict"]["ticket_feedback"] == {"T-2": "Fix it"}

    second_model = Reviewer()
    rewritten = {"T-1": draft("T-1"), "T-2": draft("T-2", "Hello, a different answer. Ticket T-1002.")}
    second = critique(second_model, base_state(rewritten, approved_drafts=first["approved_drafts"]))

    assert second_model.reviewed == [["T-2"]] and second["critic_verdict"]["skipped_unchanged"] == 1


def test_the_review_schema_asks_for_the_assessment_before_the_decision_so_the_decision_follows_from_it():
    assert list(ReviewItem.model_json_schema()["properties"]) == ["ticket_id", "assessment", "ok", "problem"]
