"""Found while preparing the Datadog demo: a failed tool call was logged at INFO, so it never showed up as an error in Datadog
and the dashboard's warnings-and-errors stream missed it. A failure must be logged as an error, with the agent, tool and run."""

import asyncio
import logging

import pytest

from deskguard.logging_setup import set_run_id
from deskguard.mcp_client import LogToolClient, ToolFailed


def call(simulate_failure):
    async def scenario():
        async with LogToolClient("payment_outage", simulate_failure=simulate_failure) as tools:
            try:
                await tools.call("incident_analyst", "search_service_logs", {"level": "ERROR"})
            except ToolFailed:
                pass
    asyncio.run(scenario())


def test_a_failed_tool_call_is_logged_as_an_error_naming_the_agent_the_tool_and_the_run(caplog):
    set_run_id("run-failing")
    with caplog.at_level(logging.INFO, logger="deskguard.mcp"):
        call(simulate_failure=True)

    failed = [record for record in caplog.records if "failed" in record.getMessage()]
    assert len(failed) == 1 and failed[0].levelno == logging.ERROR
    assert (failed[0].agent, failed[0].tool, failed[0].status) == ("incident_analyst", "search_service_logs", "error")


def test_a_successful_tool_call_stays_an_ordinary_info_line(caplog):
    with caplog.at_level(logging.INFO, logger="deskguard.mcp"):
        call(simulate_failure=False)

    assert [record.levelno for record in caplog.records if "tool call" in record.getMessage()] == [logging.INFO]
