"""The Pattern Detector against a fake model: offline and deterministic. The cluster function is the real one."""

import asyncio
import json

import httpx

from deskguard.agents.pattern_detector import make_pattern_detector
from deskguard.call_budget import CallBudget
from deskguard.model_client import ModelClient


def ticket(ticket_id, clock, subject, body="Ok."):
    return {"id": ticket_id, "created_at": f"2026-03-12T{clock}:00Z", "customer": "Aisha Rahman", "subject": subject, "body": body}


# A burst about "checkout" (4 tickets, one of them an individual card problem) and an unrelated burst about "export" (3 tickets).
TICKETS = (
    [ticket("T-1", "09:00", "Checkout error alpha"), ticket("T-2", "09:10", "Checkout broken bravo"),
     ticket("T-3", "09:20", "Checkout stuck charlie"), ticket("T-4", "09:30", "Checkout card expired delta")]
    + [ticket("T-5", "11:00", "Export question echo"), ticket("T-6", "11:10", "Export format foxtrot"), ticket("T-7", "11:20", "Export how golf")]
    + [ticket("T-8", "06:00", "Dark mode hotel")]
)


class FakeModel(httpx.AsyncBaseTransport):
    def __init__(self, decide):
        self.decide, self.requests = decide, []

    async def handle_async_request(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        user_message = next(m["content"] for m in body["messages"] if m["role"] == "user")
        bursts = json.loads(user_message.split("Bursts (JSON):\n", 1)[1])
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(self.decide(bursts))}}], "usage": {}})


def run_detector(model, tickets=TICKETS):
    budget = CallBudget(10)
    client = ModelClient("key", "test/model", budget, inner_async=model, retry_delay_seconds=0)
    agent = make_pattern_detector(client)

    async def scenario():
        try:
            return await agent({"tickets": tickets, "task": "Check for incidents"})
        finally:
            await client.aclose()
    return asyncio.run(scenario()), budget


def confirm_checkout_reject_export(bursts):
    by_word = {burst["shared_words"][0]: burst["cluster_id"] for burst in bursts}
    return {"incidents": [{"cluster_ids": [by_word["checkout"]], "affected_ticket_ids": ["T-1", "T-2", "T-3"],
                           "symptom": "Customers cannot complete checkout", "reason": "Same failure within 30 minutes"}],
            "rejected": [{"cluster_id": by_word["export"], "reason": "Routine how-to questions"}]}


def test_a_burst_the_model_confirms_becomes_an_incident_without_the_individual_problem_and_is_handed_to_the_incident_analyst():
    result, budget = run_detector(FakeModel(confirm_checkout_reject_export))

    [incident] = result["confirmed_clusters"]
    assert incident["ticket_ids"] == ["T-1", "T-2", "T-3"] and "T-4" not in incident["ticket_ids"]
    assert incident["first_ticket_at"] == "2026-03-12T09:00:00Z" and budget.used == 1
    [handoff] = result["handoffs"]
    assert (handoff["from_agent"], handoff["to_agent"]) == ("pattern_detector", "incident_analyst")
    assert handoff["info"]["ticket_ids"] == ["T-1", "T-2", "T-3"] and "cannot complete checkout" in handoff["discovered"]


def test_a_burst_the_model_rejects_is_kept_with_its_reason_and_triggers_no_handoff():
    def reject_all(bursts):
        return {"incidents": [], "rejected": [{"cluster_id": b["cluster_id"], "reason": "Routine questions"} for b in bursts]}

    result, _ = run_detector(FakeModel(reject_all))

    assert result["confirmed_clusters"] == [] and not result.get("handoffs")
    assert len(result["rejected_clusters"]) == 2 and result["proposed_cluster_count"] == 2


def test_with_no_burst_at_all_there_is_no_incident_and_the_model_is_never_called():
    quiet = [ticket("T-1", "06:00", "Dark mode alpha"), ticket("T-2", "09:00", "Invoice bravo"), ticket("T-3", "13:00", "Export charlie")]

    result, budget = run_detector(FakeModel(confirm_checkout_reject_export), quiet)

    assert result["confirmed_clusters"] == [] and budget.used == 0


def test_two_bursts_about_the_same_failure_can_be_merged_into_one_incident():
    def merge_both(bursts):
        return {"incidents": [{"cluster_ids": [b["cluster_id"] for b in bursts],
                               "affected_ticket_ids": ["T-1", "T-2", "T-3", "T-5", "T-6"],
                               "symptom": "Customers see errors", "reason": "Same failure"}], "rejected": []}

    result, _ = run_detector(FakeModel(merge_both))

    [incident] = result["confirmed_clusters"]
    assert len(incident["cluster_ids"]) == 2 and incident["ticket_ids"] == ["T-1", "T-2", "T-3", "T-5", "T-6"]


def test_invented_ticket_ids_and_ids_from_other_bursts_are_dropped_and_too_few_valid_tickets_means_no_incident():
    def sloppy(bursts):
        checkout = next(b["cluster_id"] for b in bursts if b["shared_words"][0] == "checkout")
        return {"incidents": [{"cluster_ids": [checkout], "affected_ticket_ids": ["T-1", "T-5", "T-9999"],
                               "symptom": "Errors", "reason": "Guess"}], "rejected": []}

    result, _ = run_detector(FakeModel(sloppy))

    assert result["confirmed_clusters"] == []
    reasons = " ".join(item["reason"] for item in result["rejected_clusters"])
    assert "Fewer than 3" in reasons and "no decision" in reasons  # the export burst was never judged by the model


def test_the_model_is_shown_ticket_texts_and_the_task_but_never_customer_names():
    model = FakeModel(confirm_checkout_reject_export)

    run_detector(model)

    sent = json.dumps(model.requests[0])
    assert "Checkout error alpha" in sent and "Check for incidents" in sent and "Aisha" not in sent
