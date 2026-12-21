"""The HTTP layer in front of the model API. The 'API' is an in-memory fake: offline, free and deterministic."""

import asyncio
import json

import httpx
import pytest

from deskguard.budgeted_http import build_async_client
from deskguard.call_budget import BudgetExhausted, CallBudget


class FakeApi(httpx.AsyncBaseTransport):
    def __init__(self, fail_first=0):
        self.requests, self.fail_first = [], fail_first

    async def handle_async_request(self, request):
        self.requests.append(json.loads(request.content))
        if len(self.requests) <= self.fail_first:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(200, json={"ok": True})


def client_for(budget, api, **options):
    return build_async_client(budget, inner_async=api, **options)


def test_every_request_uses_one_call_and_a_request_after_the_limit_is_refused_before_anything_is_sent():
    async def scenario():
        api, budget = FakeApi(), CallBudget(limit=2)
        async with client_for(budget, api) as client:
            await client.post("https://api.test/chat", json={"n": 1})
            await client.post("https://api.test/chat", json={"n": 2})
            with pytest.raises(BudgetExhausted, match="model-call limit of 2 reached"):
                await client.post("https://api.test/chat", json={"n": 3})
        return api, budget

    api, budget = asyncio.run(scenario())

    assert budget.used == 2 and len(api.requests) == 2


def test_a_retry_after_a_server_error_uses_a_call_of_its_own():
    async def scenario():
        api, budget = FakeApi(fail_first=2), CallBudget(limit=10)
        async with client_for(budget, api) as client:
            statuses = [(await client.post("https://api.test/chat", json={})).status_code for _ in range(3)]
        return statuses, budget.used

    statuses, used = asyncio.run(scenario())

    assert statuses == [503, 503, 200] and used == 3


def test_parallel_requests_from_many_agents_never_exceed_the_limit():
    async def scenario():
        api, budget = FakeApi(), CallBudget(limit=5)
        async with client_for(budget, api) as client:
            outcomes = await asyncio.gather(*[client.post("https://api.test/chat", json={}) for _ in range(12)],
                                            return_exceptions=True)
        return api, budget, outcomes

    api, budget, outcomes = asyncio.run(scenario())

    assert len(api.requests) == 5 and budget.used == 5
    assert sum(isinstance(outcome, BudgetExhausted) for outcome in outcomes) == 7


@pytest.mark.parametrize("sent, expected", [({"messages": []}, 300), ({"max_tokens": 5000}, 300), ({"max_tokens": 100}, 100)])
def test_the_output_cap_is_added_when_missing_and_lowered_when_too_high_but_a_smaller_value_is_kept(sent, expected):
    async def scenario():
        api = FakeApi()
        async with client_for(CallBudget(limit=5), api, max_output_tokens=300) as client:
            await client.post("https://api.test/chat", json=sent)
        return api.requests[0]["max_tokens"]

    assert asyncio.run(scenario()) == expected
