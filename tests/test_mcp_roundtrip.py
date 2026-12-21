"""Real stdio round trips to DeskGuard's own MCP server: the app is the client, no model and no network involved."""

import asyncio

import pytest

from deskguard.mcp_client import LogToolClient, ToolFailed


def run(coroutine):
    return asyncio.run(coroutine)


def test_the_server_offers_both_tools_and_a_call_returns_data_and_is_recorded_with_its_caller_and_arguments():
    async def scenario():
        async with LogToolClient("payment_outage") as client:
            names = [tool["name"] for tool in await client.list_tools()]
            result = await client.call("incident_analyst", "search_service_logs", {"service": "checkout-service", "level": "ERROR", "limit": 3})
            return names, result, client.records

    names, result, records = run(scenario())

    assert names == ["search_service_logs", "list_service_deploys"]
    assert len(result["matches"]) == 3 and result["total_matches"] >= 3
    [record] = records
    assert (record.caller, record.tool, record.ok, record.error) == ("incident_analyst", "search_service_logs", True, None)
    assert record.arguments == {"service": "checkout-service", "level": "ERROR", "limit": 3}


def test_a_rejected_argument_comes_back_as_an_error_that_says_what_to_fix_and_the_failure_is_recorded():
    async def scenario():
        async with LogToolClient("payment_outage") as client:
            with pytest.raises(ToolFailed, match="limit must be between 1 and 50"):
                await client.call("incident_analyst", "search_service_logs", {"limit": 999})
            return client.records

    [record] = run(scenario())

    assert record.ok is False and "limit must be between 1 and 50" in record.error


def test_a_simulated_tool_failure_makes_every_call_fail_and_each_failure_is_recorded():
    async def scenario():
        async with LogToolClient("payment_outage", simulate_failure=True) as client:
            for tool in ("search_service_logs", "list_service_deploys"):
                with pytest.raises(ToolFailed, match="Simulated tool failure"):
                    await client.call("incident_analyst", tool, {})
            return client.records

    records = run(scenario())

    assert [record.ok for record in records] == [False, False]
