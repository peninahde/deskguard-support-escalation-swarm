"""Per-call output limits and answers that are cut off by them (found in the first real run: a 600-token cap clipped the JSON)."""

import asyncio
import json

import httpx
import pytest
from pydantic import BaseModel

from deskguard.call_budget import CallBudget
from deskguard.model_client import ModelClient
from deskguard.structured_output import StructuredOutputFailed, ask_structured


class Answer(BaseModel):
    items: list[str]


class Api(httpx.AsyncBaseTransport):
    def __init__(self, *contents_with_reasons):
        self.script, self.sent = list(contents_with_reasons), []

    async def handle_async_request(self, request):
        self.sent.append(json.loads(request.content))
        content, reason = self.script.pop(0)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": reason}], "usage": {}})


def client(api, **options):
    return ModelClient("key", "test/model", CallBudget(10), inner_async=api, retry_delay_seconds=0, **options)


def test_a_call_asks_for_its_own_output_limit_but_never_more_than_the_overall_ceiling():
    api = Api(("hi", "stop"), ("hi", "stop"))

    async def scenario():
        model = client(api, max_output_tokens=500)
        await model.chat("a", [{"role": "user", "content": "x"}], max_tokens=300)
        await model.chat("a", [{"role": "user", "content": "x"}], max_tokens=5000)
        await model.aclose()

    asyncio.run(scenario())

    assert [request["max_tokens"] for request in api.sent] == [300, 500]


def test_an_answer_cut_off_by_the_limit_is_recognised_so_the_repair_asks_for_a_shorter_answer_and_a_final_failure_says_so():
    api = Api(('{"items": ["a", "b"', "length"), ('{"items": ["a", "b"', "length"))

    async def scenario():
        model = client(api)
        try:
            await ask_structured(model, "triage", [{"role": "user", "content": "list"}], Answer, max_tokens=50)
        finally:
            await model.aclose()

    with pytest.raises(StructuredOutputFailed, match="cut off by the output limit"):
        asyncio.run(scenario())

    assert "make it shorter" in api.sent[1]["messages"][-1]["content"]
    assert api.sent[0]["max_tokens"] == api.sent[1]["max_tokens"] == 50
