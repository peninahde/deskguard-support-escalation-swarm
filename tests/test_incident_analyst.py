"""The Incident Analyst: a scripted fake model chooses tools, the MCP server and its saved log data are REAL (local subprocess)."""

import asyncio
import json

import httpx

from deskguard.agents.incident_analyst import make_incident_analyst
from deskguard.call_budget import CallBudget
from deskguard.mcp_client import LogToolClient
from deskguard.model_client import ModelClient

INCIDENT = {"incident_id": "I1", "ticket_ids": ["T-1", "T-2", "T-3"], "symptom": "Customers cannot pay",
            "first_ticket_at": "2026-03-12T09:20:00Z", "last_ticket_at": "2026-03-12T10:10:00Z"}
SEARCH_ERRORS = {"name": "search_service_logs", "arguments": {"level": "ERROR", "start": "2026-03-12T09:00:00Z", "limit": 5}}
LIST_DEPLOYS = {"name": "list_service_deploys", "arguments": {"service": "checkout-service"}}


class ScriptedModel(httpx.AsyncBaseTransport):
    """Tool-choice requests (those that offer tools) get the next scripted choice, None meaning 'no tool, I am done'.
    The final structured request gets `finding`, computed from the real data by the test."""

    def __init__(self, choices, finding=None):
        self.choices, self.finding, self.requests = list(choices), finding or {}, []

    async def handle_async_request(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        if "tools" in body:
            choice = self.choices.pop(0) if self.choices else None
            message = {"content": "done"} if choice is None else {"content": None, "tool_calls": [
                {"id": "c1", "function": {"name": choice["name"], "arguments": json.dumps(choice["arguments"])}}]}
        else:
            message = {"content": json.dumps(self.finding)}
        return httpx.Response(200, json={"choices": [{"message": message}], "usage": {}})


def run_analyst(model, simulate_failure=False, max_steps=4, scenario="payment_outage"):
    budget = CallBudget(30)
    client = ModelClient("key", "test/model", budget, inner_async=model, retry_delay_seconds=0)

    async def scenario_run():
        async with LogToolClient(scenario, simulate_failure=simulate_failure) as tools:
            agent = make_incident_analyst(client, tools, max_steps)
            try:
                return await agent({"confirmed_clusters": [INCIDENT], "task": "Find out why payments fail"}), tools.records
            finally:
                await client.aclose()
    (result, records) = asyncio.run(scenario_run())
    return result["incident"], records, budget


def real_first_error_and_deploy():
    key = json.load(open("evaluation/answer_keys/payment_outage.json"))["incident"]
    return key


def test_the_model_chooses_tools_and_arguments_they_run_over_mcp_and_the_finding_cites_only_ids_the_tools_showed():
    key = real_first_error_and_deploy()
    finding = {"root_cause_service": key["root_cause_service"], "root_cause_code": key["root_cause_code"],
               "root_cause_log_id": key["root_cause_log_id"], "first_error_time": key["first_error_time"],
               "causal_deploy_id": key["causal_deploy_id"], "explanation": "Timeout change broke payments",
               "cited_log_ids": [key["root_cause_log_id"], "L-999999"]}  # one invented id
    search_root = {"name": "search_service_logs", "arguments": {"service": key["root_cause_service"], "code": key["root_cause_code"], "limit": 3}}
    model = ScriptedModel([search_root, LIST_DEPLOYS, None], finding)

    incident, records, _ = run_analyst(model)

    assert [(r.caller, r.tool, r.ok) for r in records] == [(("incident_analyst", "search_service_logs", True)), ("incident_analyst", "list_service_deploys", True)]
    assert records[0].arguments == search_root["arguments"]  # the arguments the model chose, recorded
    assert incident["root_cause_service"] == key["root_cause_service"] and incident["causal_deploy_id"] == key["causal_deploy_id"]
    assert incident["cited_log_ids"] == [key["root_cause_log_id"]] and incident["degraded"] is False


def test_a_deploy_id_the_tools_never_showed_is_dropped_from_the_finding():
    finding = {"root_cause_service": "checkout-service", "root_cause_code": "X", "root_cause_log_id": "L-000001",
               "first_error_time": "t", "causal_deploy_id": "d-9999", "explanation": "x", "cited_log_ids": []}
    model = ScriptedModel([SEARCH_ERRORS, None], finding)

    incident, _, _ = run_analyst(model)

    assert incident["causal_deploy_id"] is None


def test_a_rejected_argument_is_shown_to_the_model_as_an_error_so_it_can_correct_itself():
    model = ScriptedModel([{"name": "search_service_logs", "arguments": {"limit": 999}}, SEARCH_ERRORS, None],
                          {"root_cause_service": "s", "root_cause_code": "c", "root_cause_log_id": "L-000001", "first_error_time": "t",
                           "explanation": "x", "cited_log_ids": []})

    _, records, _ = run_analyst(model)

    assert [r.ok for r in records] == [False, True]
    second_step = json.dumps(model.requests[1])
    assert "limit must be between 1 and 50" in second_step


def test_when_the_log_tool_keeps_failing_the_analyst_stops_early_and_reports_an_unknown_cause_without_a_finding_call():
    model = ScriptedModel([SEARCH_ERRORS, SEARCH_ERRORS, SEARCH_ERRORS, SEARCH_ERRORS])

    incident, records, budget = run_analyst(model, simulate_failure=True)

    assert [r.ok for r in records] == [False, False] and budget.used == 2
    assert incident["degraded"] is True and incident["root_cause_service"] is None
    assert "could not be determined" in incident["explanation"]


def test_a_model_that_never_stops_calling_tools_is_cut_off_after_the_step_limit_and_still_gets_one_finding_call():
    model = ScriptedModel([SEARCH_ERRORS] * 10, {"root_cause_service": "s", "root_cause_code": "c", "root_cause_log_id": "L-000001",
                                                  "first_error_time": "t", "explanation": "x", "cited_log_ids": []})

    _, records, budget = run_analyst(model, max_steps=3)

    assert len(records) == 3 and budget.used == 4  # three tool-choice calls plus the finding
