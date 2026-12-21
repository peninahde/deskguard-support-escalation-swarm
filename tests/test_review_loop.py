"""The Drafter and the Critic wired together in the real graph, with a deliberately flawed first draft (the labelled test hook).
Only the model is a fake; the policy checker, the graph and both agents are the real ones."""

import asyncio
import json
from pathlib import Path

import httpx

from deskguard.agents.critic import make_critic
from deskguard.agents.drafter import make_drafter
from deskguard.call_budget import CallBudget
from deskguard.graph import AGENT_NAMES, build_graph
from deskguard.model_client import ModelClient
from deskguard.policy_checker import check_reply, load_rules

RULES = load_rules(Path(__file__).resolve().parent.parent / "data" / "policies.yaml")


class DraftingAndReviewingModel(httpx.AsyncBaseTransport):
    """Plays both roles by looking at who is asking: drafts clean replies, approves every draft it reviews."""

    def __init__(self):
        self.drafter_feedback_seen = []

    async def handle_async_request(self, request):
        body = json.loads(request.content)
        system, user = body["messages"][0]["content"], next(m["content"] for m in body["messages"] if m["role"] == "user")
        items = json.loads(user.split("(JSON):\n", 1)[1])
        if "You are the Drafter" in system:
            self.drafter_feedback_seen += [item["feedback"] for item in items if "feedback" in item]
            answer = {"drafts": [{"ticket_id": i["ticket_id"], "text": f"Hello, here is the answer to your question. Ticket {i['ticket_id']}."} for i in items]}
        else:
            answer = {"reviews": [{"ticket_id": i["ticket_id"], "ok": True, "problem": ""} for i in items]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(answer)}}], "usage": {}})


async def nothing(state):
    return {}


def run_swarm(inject_flaw):
    budget = CallBudget(20)
    model = DraftingAndReviewingModel()
    client = ModelClient("key", "test/model", budget, inner_async=model, retry_delay_seconds=0)
    agents = {name: nothing for name in AGENT_NAMES}
    agents["drafter"] = make_drafter(client, RULES, inject_flaw=inject_flaw)
    agents["critic"] = make_critic(client, RULES)
    state = {"tickets": [{"id": "T-1001", "subject": "Password", "body": "Reset?"}, {"id": "T-1002", "subject": "Invoice", "body": "PDF?"}],
             "kb_notes": {"T-1001": {"coverage": "full", "kb_id": "kb-001", "answer_notes": "Use the link", "missing": ""},
                          "T-1002": {"coverage": "full", "kb_id": "kb-003", "answer_notes": "Billing, Invoices", "missing": ""}},
             "triage": {"T-1001": {"needs_human": False}, "T-1002": {"needs_human": False}}, "max_revisions": 2}

    async def scenario():
        try:
            return await build_graph(agents).ainvoke(state)
        finally:
            await client.aclose()
    return asyncio.run(scenario()), model, budget


def test_a_flawed_first_draft_is_caught_by_the_critic_sent_back_with_its_feedback_and_the_revised_draft_is_approved():
    result, model, budget = run_swarm(inject_flaw=True)

    assert result["injected_flaw"]["ticket_id"] == "T-1001" and "TEST" in result["injected_flaw"]["label"]
    assert result["revision_count"] == 2 and result["critic_verdict"]["approved"] is True
    assert len(model.drafter_feedback_seen) == 1 and "P1" in model.drafter_feedback_seen[0]
    assert check_reply(result["drafts"]["T-1001"]["text"], RULES, is_incident_ticket=False) == []
    assert [e["agent"] for e in result["timeline"] if e["agent"] in ("drafter", "critic")] == ["drafter", "critic", "drafter", "critic"]
    assert budget.used == 4  # draft, review (the flawed reply skipped it), redraft, review


def test_without_the_test_flaw_clean_drafts_are_approved_in_one_round_with_no_revision():
    result, _, budget = run_swarm(inject_flaw=False)

    assert result["revision_count"] == 1 and result["critic_verdict"]["approved"] is True and budget.used == 2
