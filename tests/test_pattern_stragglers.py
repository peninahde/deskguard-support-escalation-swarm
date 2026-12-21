"""Straggler review in the Pattern Detector: tickets that arrived during an incident but use different words."""

import asyncio
import json

import httpx

from deskguard.agents.pattern_detector import make_pattern_detector
from deskguard.call_budget import CallBudget
from deskguard.model_client import ModelClient


def ticket(ticket_id, clock, subject):
    return {"id": ticket_id, "created_at": f"2026-03-12T{clock}:00Z", "customer": "Aisha Rahman", "subject": subject, "body": "Ok."}


# Three tickets share "checkout"; T-4 arrives in the middle of them with different words; T-5 arrives hours later.
TICKETS = [ticket("T-1", "09:00", "Checkout error alpha"), ticket("T-2", "09:10", "Checkout broken bravo"),
           ticket("T-3", "09:20", "Checkout stuck charlie"), ticket("T-4", "09:15", "Spinner never ends"),
           ticket("T-5", "13:00", "Spinner again")]


class FakeModel(httpx.AsyncBaseTransport):
    def __init__(self, stragglers):
        self.stragglers, self.requests = stragglers, []

    async def handle_async_request(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        user = next(m["content"] for m in body["messages"] if m["role"] == "user")
        if "Bursts (JSON)" in user:
            burst = json.loads(user.split("Bursts (JSON):\n", 1)[1])[0]
            answer = {"incidents": [{"cluster_ids": [burst["cluster_id"]], "affected_ticket_ids": ["T-1", "T-2", "T-3"],
                                     "symptom": "Customers cannot check out", "reason": "same failure"}], "rejected": []}
        else:
            answer = {"same_failure_ticket_ids": self.stragglers, "reason": "same failure, other words"}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(answer)}}], "usage": {}})


def run_detector(model, tickets=TICKETS, review=True):
    budget = CallBudget(10)
    client = ModelClient("key", "test/model", budget, inner_async=model, retry_delay_seconds=0)
    agent = make_pattern_detector(client, review_stragglers=review)

    async def scenario():
        try:
            return await agent({"tickets": tickets, "task": "Check"})
        finally:
            await client.aclose()
    return asyncio.run(scenario()), budget


def test_a_ticket_inside_the_incident_window_that_the_model_says_reports_the_same_failure_joins_the_incident_and_the_handoff():
    result, budget = run_detector(FakeModel(["T-4"]))

    [incident] = result["confirmed_clusters"]
    assert incident["ticket_ids"] == ["T-1", "T-2", "T-3", "T-4"] and budget.used == 2
    assert result["handoffs"][0]["info"]["ticket_ids"] == ["T-1", "T-2", "T-3", "T-4"]


def test_only_tickets_arriving_during_the_incident_are_offered_and_ids_the_model_invents_or_takes_from_outside_are_ignored():
    model = FakeModel(["T-5", "T-9999"])

    result, _ = run_detector(model)

    offered = model.requests[1]["messages"][1]["content"]
    assert "Spinner never ends" in offered and "Spinner again" not in offered and "Aisha" not in offered
    assert result["confirmed_clusters"][0]["ticket_ids"] == ["T-1", "T-2", "T-3"]


def test_with_nobody_arriving_during_the_incident_there_is_no_second_model_call():
    result, budget = run_detector(FakeModel(["T-4"]), TICKETS[:3] + TICKETS[4:])

    assert result["confirmed_clusters"][0]["ticket_ids"] == ["T-1", "T-2", "T-3"] and budget.used == 1
