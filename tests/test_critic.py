"""The Critic against a fake reviewing model: offline and deterministic. The policy checker and policy file are the real ones."""

import asyncio
import json
from pathlib import Path

import httpx

from deskguard.agents.critic import make_critic
from deskguard.call_budget import CallBudget
from deskguard.model_client import ModelClient
from deskguard.policy_checker import load_rules

RULES = load_rules(Path(__file__).resolve().parent.parent / "data" / "policies.yaml")
GOOD = "Hello, here is how to reset your password in settings. Ticket T-0001."


class FakeReviewer(httpx.AsyncBaseTransport):
    """Approves every draft except the ticket ids in `reject`; leaves out `forget`."""

    def __init__(self, reject=(), forget=()):
        self.reject, self.forget, self.requests, self.reviewed = set(reject), set(forget), [], []

    async def handle_async_request(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        user_message = next(m["content"] for m in body["messages"] if m["role"] == "user")
        items = json.loads(user_message.split("(JSON):\n", 1)[1])
        self.reviewed += [i["ticket_id"] for i in items]
        reviews = [{"ticket_id": i["ticket_id"], "ok": i["ticket_id"] not in self.reject,
                    "problem": "" if i["ticket_id"] not in self.reject else "Claims a feature the notes do not mention"}
                   for i in items if i["ticket_id"] not in self.forget]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"reviews": reviews})}}], "usage": {}})


def ticket(ticket_id):
    return {"id": ticket_id, "customer": "Aisha Rahman", "subject": "Password", "body": "How do I reset it?"}


def state(drafts, **extra):
    return {"tickets": [ticket(i) for i in drafts], "drafts": drafts, "kb_notes": {i: {"answer_notes": "Use reset link", "missing": ""} for i in drafts},
            **extra}


def run_critic(model, current_state):
    budget = CallBudget(20)
    client = ModelClient("key", "test/model", budget, inner_async=model, retry_delay_seconds=0)
    agent = make_critic(client, RULES)

    async def scenario():
        try:
            return await agent(current_state)
        finally:
            await client.aclose()
    return asyncio.run(scenario())["critic_verdict"], budget


def reply(text, basis="kb:kb-001"):
    return {"kind": "reply", "text": text, "basis": basis}


def test_clean_replies_that_the_reviewer_accepts_are_approved():
    verdict, budget = run_critic(FakeReviewer(), state({"T-1": reply(GOOD)}))

    assert verdict["approved"] is True and verdict["ticket_feedback"] == {} and budget.used == 1


def test_a_policy_violation_is_reported_with_the_rule_and_the_offending_words_and_that_reply_skips_the_model_review():
    model = FakeReviewer()
    flawed = reply(GOOD + " We will give you a full refund of $50 right away.")

    verdict, _ = run_critic(model, state({"T-1": flawed, "T-2": reply(GOOD)}))

    assert verdict["approved"] is False and verdict["policy_violations"] == {"T-1": ["P1"]}
    assert "P1" in verdict["ticket_feedback"]["T-1"] and "full refund" in verdict["ticket_feedback"]["T-1"]
    assert model.reviewed == ["T-2"]


def test_the_incident_apology_rule_applies_only_to_incident_tickets():
    no_apology = reply("Hello, we are looking into it. Ticket T-0001.", basis="incident")
    incident = {"confirmed_clusters": [{"ticket_ids": ["T-1"], "symptom": "Customers cannot pay"}]}

    flagged, _ = run_critic(FakeReviewer(), state({"T-1": no_apology}, **incident))
    ordinary, _ = run_critic(FakeReviewer(), state({"T-1": no_apology}))

    assert flagged["policy_violations"] == {"T-1": ["P3"]} and ordinary["approved"] is True


def test_a_reply_the_reviewer_rejects_comes_back_with_the_reviewers_one_sentence_of_feedback():
    verdict, _ = run_critic(FakeReviewer(reject=["T-1"]), state({"T-1": reply(GOOD), "T-2": reply(GOOD)}))

    assert verdict["approved"] is False
    assert verdict["ticket_feedback"] == {"T-1": "Claims a feature the notes do not mention"}


def test_escalation_notes_are_not_policy_checked_but_an_empty_one_is_sent_back():
    drafts = {"T-1": {"kind": "escalation", "text": "Security report: lock the account first", "basis": "human_only"},
              "T-2": {"kind": "escalation", "text": "  ", "basis": "no_kb_answer"}}
    model = FakeReviewer()

    verdict, budget = run_critic(model, state(drafts))

    assert list(verdict["ticket_feedback"]) == ["T-2"] and budget.used == 0


def test_a_reply_the_reviewer_forgot_is_listed_as_unreviewed_and_the_caught_test_flaw_is_reported():
    flawed = reply(GOOD + " We will give you a full refund of $50 right away.")
    current = state({"T-1": flawed, "T-2": reply(GOOD)}, injected_flaw={"ticket_id": "T-1", "label": "TEST"})

    verdict, _ = run_critic(FakeReviewer(forget=["T-2"]), current)

    assert verdict["unreviewed_ticket_ids"] == ["T-2"] and verdict["caught_injected_flaw"] is True


def test_the_reviewer_sees_the_draft_and_the_notes_but_never_customer_names():
    model = FakeReviewer()

    run_critic(model, state({"T-1": reply(GOOD)}))

    sent = json.dumps(model.requests)
    assert "Use reset link" in sent and GOOD in sent and "Aisha" not in sent
