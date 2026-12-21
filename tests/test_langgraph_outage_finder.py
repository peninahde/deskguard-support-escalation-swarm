"""The LangGraph outage finder, run offline with the perfect fake model (it checks wiring, budget and reset, not model quality)."""

import asyncio

import pytest
from oracle_model import OracleModel

from deskguard.comparison.common import INPUTS
from deskguard.comparison.langgraph_workflow import run_outage_finder


def run(scenario, **options):
    return asyncio.run(run_outage_finder(scenario, "k", transport=OracleModel(scenario), **options))


@pytest.mark.parametrize("scenario", INPUTS)
def test_each_of_the_three_inputs_finds_the_outage_and_its_cause_and_passes_the_incident_check(scenario):
    row = run(scenario)

    assert row.success and row.status == "completed" and row.framework == "langgraph"
    assert row.finding["root_cause_service"] and row.finding["causal_deploy_id"]


def test_the_finder_hands_what_it_discovered_to_the_investigator_who_then_uses_the_mcp_log_tools():
    row = run("payment_outage")

    assert (row.handoff["from_agent"], row.handoff["to_agent"]) == ("pattern_detector", "incident_analyst")
    assert row.handoff["info"]["ticket_ids"] and row.handoff["discovered"]
    assert row.tool_calls and all(call["caller"] == "incident_analyst" and call["ok"] for call in row.tool_calls)


def test_a_call_limit_of_two_stops_the_run_with_the_reason_and_never_exceeds_the_limit():
    row = run("payment_outage", max_calls=2)

    assert row.status == "stopped" and not row.success and "limit" in row.reason and row.model_calls == 2


def test_a_failing_log_tool_ends_the_run_without_a_success_and_records_the_tool_error():
    row = run("payment_outage", simulate_tool_failure=True)

    assert not row.success and any(not call["ok"] and call["error"] for call in row.tool_calls)


def test_runs_after_each_other_start_from_a_fresh_allowance_and_fresh_counts():
    first, second = run("payment_outage"), run("payment_outage")

    assert first.model_calls == second.model_calls > 0 and first.total_tokens == second.total_tokens


def test_a_scenario_without_an_incident_is_reported_as_no_incident_and_does_not_start_the_investigator():
    row = run("control_no_outage")

    assert row.handoff is None and row.tool_calls == [] and row.finding is None
