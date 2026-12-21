"""Hidden reasoning is switched off in every model request (found in real runs: it used up the output limit and cut answers off)."""

import asyncio
import json

import httpx

from deskguard.call_budget import CallBudget
from deskguard.model_client import ModelClient


class Api(httpx.AsyncBaseTransport):
    def __init__(self):
        self.sent = []

    async def handle_async_request(self, request):
        self.sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}], "usage": {}})


def send(**options):
    api = Api()

    async def scenario():
        model = ModelClient("key", "test/model", CallBudget(5), inner_async=api, **options)
        await model.chat("a", [{"role": "user", "content": "x"}])
        await model.aclose()
    asyncio.run(scenario())
    return api.sent[0]


def test_reasoning_is_disabled_in_every_request_by_default():
    assert send()["reasoning"] == {"enabled": False}


def test_the_reasoning_setting_can_be_changed_or_left_out_for_a_model_that_rejects_it():
    assert send(reasoning={"effort": "low"})["reasoning"] == {"effort": "low"}
    assert "reasoning" not in send(reasoning=None)
