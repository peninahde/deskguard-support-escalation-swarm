"""The model client against an in-memory fake API: retries are counted, usage is added up, nothing is sent over the network."""

import asyncio
import json

import httpx
import pytest

from deskguard.call_budget import BudgetExhausted, CallBudget
from deskguard.model_client import ModelCallFailed, ModelClient

ANSWER = {"choices": [{"message": {"content": "Hello"}}], "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.002}}


class ScriptedApi(httpx.AsyncBaseTransport):
    """Answers with the next scripted outcome: a status code, an exception, or the normal answer."""

    def __init__(self, *script):
        self.script, self.requests = list(script), []

    async def handle_async_request(self, request):
        self.requests.append(request)
        outcome = self.script.pop(0) if self.script else 200
        if isinstance(outcome, Exception):
            raise outcome
        return httpx.Response(outcome, json=ANSWER if outcome == 200 else {"error": "x"})


def client(api, limit=10, **options):
    budget = CallBudget(limit)
    return ModelClient("secret-key-123", "test/model", budget, inner_async=api, retry_delay_seconds=0, **options), budget


def ask(model_client, agent="triage"):
    async def scenario():
        try:
            return await model_client.chat(agent, [{"role": "user", "content": "hi"}])
        finally:
            await model_client.aclose()
    return asyncio.run(scenario())


def test_a_normal_reply_is_returned_and_its_tokens_and_cost_are_recorded_per_agent():
    model_client, budget = client(ScriptedApi())

    reply = ask(model_client, "triage")

    assert reply.text == "Hello" and budget.used == 1
    assert (model_client.usage.total_tokens, model_client.usage.cost) == (120, 0.002)
    assert model_client.usage.by_agent["triage"]["calls"] == 1


def test_a_busy_server_is_retried_and_every_attempt_uses_a_call_from_the_budget():
    api = ScriptedApi(503, 429, 200)
    model_client, budget = client(api)

    reply = ask(model_client)

    assert reply.text == "Hello" and budget.used == 3 and len(api.requests) == 3


def test_a_timeout_is_retried_and_after_the_last_attempt_the_failure_is_reported_with_all_attempts_counted():
    api = ScriptedApi(httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow"))
    model_client, budget = client(api, max_attempts=3)

    with pytest.raises(ModelCallFailed, match="3 attempts.*timed out"):
        ask(model_client)

    assert budget.used == 3


def test_a_refused_request_such_as_a_bad_key_is_not_retried():
    api = ScriptedApi(401)
    model_client, budget = client(api)

    with pytest.raises(ModelCallFailed, match="HTTP 401"):
        ask(model_client)

    assert budget.used == 1


def test_when_the_budget_runs_out_during_retries_the_run_stops_with_the_limit_reason_instead_of_retrying_further():
    api = ScriptedApi(503, 503, 503)
    model_client, budget = client(api, limit=2)

    with pytest.raises(BudgetExhausted, match="model-call limit of 2 reached"):
        ask(model_client)

    assert len(api.requests) == 2


def test_the_api_key_is_sent_as_a_header_and_never_appears_in_the_request_body():
    api = ScriptedApi()
    model_client, _ = client(api)

    ask(model_client)

    assert api.requests[0].headers["authorization"] == "Bearer secret-key-123"
    assert "secret-key-123" not in api.requests[0].content.decode()
    assert json.loads(api.requests[0].content)["usage"] == {"include": True}


def test_a_model_that_chooses_a_tool_has_its_name_and_arguments_returned_as_data():
    class ToolChoice(ScriptedApi):
        async def handle_async_request(self, request):
            answer = {"choices": [{"message": {"content": None, "tool_calls": [
                {"function": {"name": "search_service_logs", "arguments": "{\"level\": \"ERROR\", \"limit\": 5}"}}]}}]}
            return httpx.Response(200, json=answer)

    model_client, _ = client(ToolChoice())

    reply = ask(model_client)

    assert reply.tool_calls == [{"name": "search_service_logs", "arguments": {"level": "ERROR", "limit": 5}}]
