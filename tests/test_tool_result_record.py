"""The run record keeps what each MCP tool call returned (a short preview), not only who called it and with what arguments."""

import asyncio

from oracle_model import OracleModel

from deskguard.runner import RunConfig, run_swarm

PREVIEW_LIMIT = 300


def run(**options):
    config = RunConfig(scenario="payment_outage", task="Handle today's tickets", **options)
    return asyncio.run(run_swarm(config, "test-key", transport=OracleModel("payment_outage")))


def test_a_successful_tool_call_is_recorded_with_a_short_preview_of_the_log_data_it_returned():
    calls = run().tool_calls

    assert calls and all(call["result"] and len(call["result"]) <= PREVIEW_LIMIT + 1 for call in calls)
    assert "matches" in calls[0]["result"] or "deploys" in calls[0]["result"]


def test_a_failed_tool_call_has_its_error_recorded_and_no_result():
    calls = run(simulate_tool_failure=True).tool_calls

    assert calls and all(call["ok"] is False and call["error"] and call["result"] is None for call in calls)
