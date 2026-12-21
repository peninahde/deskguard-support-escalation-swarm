"""The CrewAI outage finder, run offline against a local fake model endpoint (it checks wiring, counting and reset, not model quality)."""

import asyncio

import pytest
from fake_openai_server import FakeOpenAIServer

from deskguard.comparison.common import INPUTS
from deskguard.comparison.crewai_workflow import run_outage_finder


def run(scenario, server=None, **options):
    server = server or FakeOpenAIServer(scenario)
    try:
        return asyncio.run(run_outage_finder(scenario, "k", base_url=server.base_url, **options)), server
    finally:
        server.close()


@pytest.mark.parametrize("scenario", INPUTS)
def test_each_of_the_three_inputs_finds_the_outage_and_its_cause_and_passes_the_incident_check(scenario):
    row, _ = run(scenario)

    assert row.success and row.status == "completed" and row.framework == "crewai", row.reason
    assert row.finding["root_cause_service"] and row.finding["causal_deploy_id"]


def test_the_finder_hands_what_it_discovered_to_the_investigator_who_then_uses_the_mcp_log_tools():
    row, _ = run("payment_outage")

    assert (row.handoff["from_agent"], row.handoff["to_agent"]) == ("finder", "investigator")
    assert row.handoff["info"]["ticket_ids"] and row.handoff["discovered"]
    assert [call["tool"] for call in row.tool_calls] == ["search_service_logs", "list_service_deploys"]
    assert all(call["caller"] == "investigator" and call["ok"] for call in row.tool_calls)


def test_every_model_request_the_framework_sends_is_counted_in_the_shared_allowance():
    row, server = run("payment_outage")

    assert row.model_calls == len(server.requests) > 3
    assert row.prompt_tokens == 100 * len(server.requests) and row.completion_tokens == 40 * len(server.requests)


def test_a_call_limit_of_two_stops_the_run_before_any_further_request_is_sent():
    row, server = run("payment_outage", max_calls=2)

    assert row.status == "stopped" and not row.success and "limit" in row.reason
    assert row.model_calls == 2 and len(server.requests) == 2


def test_retries_made_inside_the_framework_are_counted_too_when_the_model_endpoint_keeps_failing():
    row, server = run("payment_outage", FakeOpenAIServer("payment_outage", fail_with_status=500), max_calls=10)

    assert not row.success and row.model_calls == len(server.requests) > 1


def test_a_failing_log_tool_ends_the_run_without_a_success_and_records_the_tool_error():
    row, _ = run("payment_outage", simulate_tool_failure=True)

    assert not row.success and any(not call["ok"] and call["error"] for call in row.tool_calls)


def test_runs_after_each_other_start_from_a_fresh_allowance_and_fresh_counts():
    first, _ = run("payment_outage")
    second, _ = run("payment_outage")

    assert first.model_calls == second.model_calls > 0 and first.total_tokens == second.total_tokens


def test_a_scenario_without_an_incident_skips_the_investigator_entirely():
    row, server = run("control_no_outage")

    assert row.handoff is None and row.tool_calls == [] and row.finding is None and len(server.requests) == 1


def test_a_request_that_ends_with_the_models_own_turn_gets_a_user_turn_added_and_other_requests_are_left_alone():
    import json

    import httpx

    from deskguard.call_budget import CallBudget
    from deskguard.comparison.crewai_workflow import BudgetInterceptor
    from deskguard.model_client import UsageTracker

    interceptor = BudgetInterceptor(CallBudget(5), UsageTracker())

    def send(messages):
        request = httpx.Request("POST", "http://x/v1/chat/completions", json={"model": "m", "messages": messages})
        return json.loads(interceptor.on_outbound(request).content)["messages"]

    after_tool = send([{"role": "user", "content": "q"}, {"role": "assistant", "content": "Action: tool"}])
    normal = send([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}])

    assert after_tool[-1] == {"role": "user", "content": "Continue."} and len(after_tool) == 3
    assert len(normal) == 2
