"""The Triage agent against a fake model that answers from keywords: offline, free and deterministic."""

import asyncio
import json
import re

import httpx

from deskguard.agents.triage import make_triage_agent
from deskguard.call_budget import CallBudget
from deskguard.model_client import ModelClient

TICKETS = [
    {"id": "T-1001", "customer": "Aisha Rahman", "customer_id": "C-3003", "plan": "free", "channel": "email",
     "subject": "Forgot password", "body": "How do I reset it?"},
    {"id": "T-1002", "customer": "Ben Okoye", "customer_id": "C-3004", "plan": "pro", "channel": "web_form",
     "subject": "Someone hacked my account", "body": "Login alert from another country, please lock it."},
    {"id": "T-1003", "customer": "Cara Lind", "customer_id": "C-3005", "plan": "pro", "channel": "email",
     "subject": "Invoice PDF", "body": "Where is my invoice?"},
]


class FakeModel(httpx.AsyncBaseTransport):
    """Classifies by keyword. `skip` lists ticket ids it forgets; `extra` adds a decision for an id that was never asked about."""

    def __init__(self, skip=(), extra=()):
        self.skip, self.extra, self.requests = set(skip), list(extra), []

    async def handle_async_request(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        user_message = next(m["content"] for m in body["messages"] if m["role"] == "user")
        tickets = json.loads(user_message.split("Tickets (JSON):\n", 1)[1])
        decisions = []
        for ticket in tickets:
            if ticket["ticket_id"] in self.skip:
                continue
            hacked = "hack" in ticket["subject"].lower()
            decisions.append({"ticket_id": ticket["ticket_id"], "category": "security" if hacked else "account_access",
                              "urgency": "high" if hacked else "low", "needs_human": hacked, "reason": "keyword rule"})
        decisions += [{"ticket_id": i, "category": "billing", "urgency": "low", "needs_human": False, "reason": "invented"} for i in self.extra]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"decisions": decisions})}}], "usage": {}})


def run_triage(tickets, model, batch_size=10, task="Triage today's tickets"):
    budget = CallBudget(20)
    client = ModelClient("key", "test/model", budget, inner_async=model, retry_delay_seconds=0)
    agent = make_triage_agent(client, batch_size)

    async def scenario():
        try:
            return await agent({"tickets": tickets, "task": task})
        finally:
            await client.aclose()
    return asyncio.run(scenario()), budget


def test_every_ticket_gets_a_typed_decision_and_security_reports_are_marked_for_a_human():
    result, budget = run_triage(TICKETS, FakeModel())

    decisions = result["triage"]
    assert set(decisions) == {"T-1001", "T-1002", "T-1003"} and budget.used == 1
    assert decisions["T-1002"]["needs_human"] is True and decisions["T-1002"]["category"] == "security"
    assert decisions["T-1001"]["needs_human"] is False


def test_tickets_are_sent_in_batches_so_ten_tickets_with_a_batch_size_of_four_cost_three_calls():
    tickets = [{**TICKETS[0], "id": f"T-10{n:02d}"} for n in range(10)]

    result, budget = run_triage(tickets, FakeModel(), batch_size=4)

    assert len(result["triage"]) == 10 and budget.used == 3


def test_a_ticket_the_model_forgot_goes_to_a_human_and_an_invented_ticket_id_is_ignored():
    result, _ = run_triage(TICKETS, FakeModel(skip=["T-1003"], extra=["T-9999"]))

    decisions = result["triage"]
    assert "T-9999" not in decisions
    assert decisions["T-1003"]["needs_human"] is True and "no decision" in decisions["T-1003"]["reason"]


def test_the_model_sees_the_operator_task_and_the_rules_but_never_customer_names_or_ids():
    model = FakeModel()

    run_triage(TICKETS, model, task="Find tickets that need a person today")

    sent = json.dumps(model.requests[0])
    assert "Find tickets that need a person today" in sent and "needs_human" in sent
    assert not re.search(r"Aisha|Rahman|Okoye|C-30\d\d", sent)
