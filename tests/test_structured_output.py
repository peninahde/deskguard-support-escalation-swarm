"""Typed answers from the model, against a scripted fake API: offline, free and deterministic."""

import asyncio
import json
from typing import Literal

import httpx
import pytest
from pydantic import BaseModel

from deskguard.call_budget import CallBudget
from deskguard.model_client import ModelClient
from deskguard.structured_output import StructuredOutputFailed, ask_structured


class Decision(BaseModel):
    action: Literal["reply", "escalate"]
    reason: str


class Replies(httpx.AsyncBaseTransport):
    """Gives the model's answers in order and remembers what it was sent."""

    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []

    async def handle_async_request(self, request):
        self.sent.append(json.loads(request.content))
        content = self.answers.pop(0)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


def ask(*answers, limit=10):
    api, budget = Replies(*answers), CallBudget(limit)
    model_client = ModelClient("key", "test/model", budget, inner_async=api, retry_delay_seconds=0)

    async def scenario():
        try:
            return await ask_structured(model_client, "triage", [{"role": "user", "content": "ticket text"}], Decision)
        finally:
            await model_client.aclose()
    return scenario, api, budget


def test_a_valid_json_answer_becomes_a_typed_object_with_one_call_and_the_schema_is_sent_to_the_model():
    scenario, api, budget = ask('{"action": "escalate", "reason": "refund dispute"}')

    decision = asyncio.run(scenario())

    assert decision == Decision(action="escalate", reason="refund dispute") and budget.used == 1
    assert "escalate" in json.dumps(api.sent[0]["messages"])  # the schema's allowed values were shown to the model


def test_an_answer_wrapped_in_a_code_fence_and_chatter_is_still_accepted_without_a_repair_call():
    scenario, _, budget = ask('Sure! ```json\n{"action": "reply", "reason": "covered by the KB"}\n``` Hope that helps.')

    assert asyncio.run(scenario()).action == "reply" and budget.used == 1


def test_an_invalid_answer_gets_exactly_one_repair_call_that_is_counted_and_that_shows_the_model_what_was_wrong():
    scenario, api, budget = ask('{"action": "maybe", "reason": "unsure"}', '{"action": "reply", "reason": "fixed"}')

    decision = asyncio.run(scenario())

    assert decision.action == "reply" and budget.used == 2
    assert "not valid" in api.sent[1]["messages"][-1]["content"]


def test_an_answer_that_is_still_wrong_after_the_repair_is_reported_as_a_failure_and_no_third_call_is_made():
    scenario, api, budget = ask("not json at all", '{"action": "nope", "reason": "x"}')

    with pytest.raises(StructuredOutputFailed, match="triage.*Decision"):
        asyncio.run(scenario())

    assert budget.used == 2 and len(api.sent) == 2
