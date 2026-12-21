"""The Drafter against a fake model that writes a recognisable text per ticket: offline and deterministic."""

import asyncio
import json
from pathlib import Path

import httpx

from deskguard.agents.drafter import FLAWED_SENTENCE, make_drafter
from deskguard.call_budget import CallBudget
from deskguard.model_client import ModelClient
from deskguard.policy_checker import check_reply, load_rules

RULES = load_rules(Path(__file__).resolve().parent.parent / "data" / "policies.yaml")


class FakeModel(httpx.AsyncBaseTransport):
    """Writes '<mode> for <ticket id>' for each ticket. `forget` lists ticket ids it leaves out."""

    def __init__(self, forget=()):
        self.forget, self.requests, self.items = set(forget), [], []

    async def handle_async_request(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        user_message = next(m["content"] for m in body["messages"] if m["role"] == "user")
        items = json.loads(user_message.split("(JSON):\n", 1)[1])
        self.items += items
        drafts = [{"ticket_id": i["ticket_id"], "text": f"Hello, {i['mode']} for {i['ticket_id']}"} for i in items if i["ticket_id"] not in self.forget]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"drafts": drafts})}}], "usage": {}})


def ticket(ticket_id, subject="Question"):
    return {"id": ticket_id, "customer": "Aisha Rahman", "subject": subject, "body": "Please help"}


TICKETS = [ticket("T-1"), ticket("T-2"), ticket("T-3"), ticket("T-4"), ticket("T-5")]
STATE = {
    "tickets": TICKETS,
    "triage": {"T-1": {"needs_human": True, "reason": "Security report"}, "T-2": {"needs_human": False}, "T-3": {"needs_human": False},
               "T-4": {"needs_human": False}, "T-5": {"needs_human": True, "reason": "Money dispute"}},
    "kb_notes": {"T-2": {"coverage": "full", "kb_id": "kb-001", "answer_notes": "Use the reset link", "missing": ""},
                 "T-3": {"coverage": "none", "kb_id": None, "answer_notes": "", "missing": "No article"},
                 "T-4": {"coverage": "partial", "kb_id": "kb-003", "answer_notes": "PDF only", "missing": "Excel"},
                 "T-5": {"coverage": "full", "kb_id": "kb-004", "answer_notes": "Refund rules", "missing": ""}},
    "confirmed_clusters": [{"ticket_ids": ["T-4", "T-5"], "symptom": "Customers cannot pay"}],
    "incident": {"root_cause_service": "checkout-service", "explanation": "Timeout deploy d-2005 broke payments"},
    "task": "Reply to today's tickets",
}


def run_drafter(model, state=STATE, inject_flaw=False):
    budget = CallBudget(20)
    client = ModelClient("key", "test/model", budget, inner_async=model, retry_delay_seconds=0)
    agent = make_drafter(client, RULES, inject_flaw=inject_flaw)

    async def scenario():
        try:
            return await agent(state)
        finally:
            await client.aclose()
    return asyncio.run(scenario())


def test_each_ticket_gets_the_kind_of_handling_the_rules_say_and_human_only_comes_before_incident_before_knowledge():
    drafts = run_drafter(FakeModel())["drafts"]

    assert {i: (d["kind"], d["basis"]) for i, d in drafts.items()} == {
        "T-1": ("escalation", "human_only"),
        "T-2": ("reply", "kb:kb-001"),
        "T-3": ("escalation", "no_kb_answer"),
        "T-4": ("reply", "incident"),     # an incident ticket gets the apology even though an article partly matches
        "T-5": ("escalation", "human_only"),  # a money dispute inside the incident still goes to a person
    }


def test_the_model_is_told_the_policy_rules_and_the_symptom_but_never_customer_names_or_internal_incident_details():
    model = FakeModel()

    run_drafter(model)

    sent = json.dumps(model.requests)
    assert "No refund promises or amounts" in sent and "Customers cannot pay" in sent
    assert not any(secret in sent for secret in ("Aisha", "checkout-service", "d-2005", "Timeout deploy"))


def test_a_revision_rewrites_only_the_tickets_the_critic_sent_back_using_its_feedback_and_keeps_the_rest_unchanged():
    first = run_drafter(FakeModel())
    state = {**STATE, **first, "critic_verdict": {"approved": False, "ticket_feedback": {"T-2": "Add the reset link steps"}}}
    model = FakeModel()

    second = run_drafter(model, state)

    assert [item["ticket_id"] for item in model.items] == ["T-2"]
    assert model.items[0]["feedback"] == "Add the reset link steps" and "previous_draft" in model.items[0]
    assert second["revision_count"] == 2
    assert {i: d for i, d in second["drafts"].items() if i != "T-2"} == {i: d for i, d in first["drafts"].items() if i != "T-2"}


def test_a_ticket_the_model_forgot_becomes_an_escalation_instead_of_an_empty_reply():
    drafts = run_drafter(FakeModel(forget=["T-2"]))["drafts"]

    assert drafts["T-2"]["kind"] == "escalation" and drafts["T-2"]["basis"] == "no_draft" and drafts["T-2"]["text"]


def test_the_deliberate_test_flaw_is_off_by_default_added_once_to_a_knowledge_reply_when_asked_and_labelled_and_catchable():
    assert "injected_flaw" not in run_drafter(FakeModel())

    result = run_drafter(FakeModel(), inject_flaw=True)

    assert result["injected_flaw"]["ticket_id"] == "T-2" and "TEST" in result["injected_flaw"]["label"]
    flawed = result["drafts"]["T-2"]
    assert flawed["text"].endswith(FLAWED_SENTENCE) and "TEST" in flawed["injected_flaw"]
    assert "P1" in [violation.rule_id for violation in check_reply(flawed["text"], RULES, is_incident_ticket=False)]
    state = {**STATE, **result, "critic_verdict": {"approved": False, "ticket_feedback": {"T-2": "Remove the refund promise"}}}
    revised = run_drafter(FakeModel(), state, inject_flaw=True)
    assert "injected_flaw" not in revised  # the flaw is only ever added in the first round
    assert FLAWED_SENTENCE not in revised["drafts"]["T-2"]["text"]
