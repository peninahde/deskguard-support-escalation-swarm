"""Whole runs of the swarm with a perfect fake model (offline): wiring, the call limit, tool failure, the task check and concurrency."""

import asyncio

from oracle_model import OracleModel

from deskguard.runner import RunConfig, run_swarm


def run(scenario="payment_outage", **options):
    config = RunConfig(scenario=scenario, task="Handle today's tickets and check for an outage", **options)
    return asyncio.run(run_swarm(config, "test-key", transport=OracleModel(scenario)))


def test_a_full_run_with_a_perfect_model_completes_and_the_task_check_passes_before_it_is_reported():
    result = run()

    assert result.status == "completed" and result.passed is True and result.check_reasons == []
    assert result.summary["incident_declared"] and result.summary["root_cause_service"] == "checkout-service"
    assert result.summary["replies"] + result.summary["escalations"] == result.summary["tickets"] == 30
    assert 0 < result.calls_used <= result.call_limit and result.total_tokens > 0 and result.cost > 0
    assert [h["to_agent"] for h in result.handoffs] == ["incident_analyst"]
    assert all(call["caller"] == "incident_analyst" for call in result.tool_calls) and len(result.tool_calls) == 2


def test_the_control_scenario_with_no_outage_completes_without_declaring_one_and_without_using_the_log_tools():
    result = run("control_no_outage")

    assert result.status == "completed" and result.summary["incident_declared"] is False and result.tool_calls == []


def test_a_very_low_call_limit_stops_the_run_with_the_reason_and_never_exceeds_the_limit():
    result = run(max_calls=4)

    assert result.status == "stopped" and result.passed is False
    assert result.reason == "model-call limit of 4 reached" and result.calls_used == 4


def test_a_failing_log_tool_leaves_the_cause_unknown_so_the_task_check_fails_with_a_reason_but_the_run_still_ends_cleanly():
    result = run(simulate_tool_failure=True)

    assert result.status == "failed" and result.passed is False
    assert [call["ok"] for call in result.tool_calls] == [False, False]
    assert "cause" in result.reason.lower() or "Incident" in result.reason


def test_the_labelled_flawed_draft_is_caught_and_revised_and_the_run_still_passes():
    result = run(inject_flawed_draft=True)

    assert result.status == "completed" and result.passed is True
    assert result.summary["revisions"] == 1 and "TEST" in result.summary["injected_flaw"]["label"]


def test_two_runs_at_the_same_time_keep_separate_ids_budgets_and_overlapping_start_and_end_times():
    async def both():
        first = run_swarm(RunConfig("payment_outage", "Task one"), "k", transport=OracleModel("payment_outage"))
        second = run_swarm(RunConfig("login_outage", "Task two", max_calls=40), "k", transport=OracleModel("login_outage"))
        return await asyncio.gather(first, second)

    one, two = asyncio.run(both())

    assert one.run_id != two.run_id and one.scenario == "payment_outage" and two.scenario == "login_outage"
    assert one.call_limit == 60 and two.call_limit == 40
    assert one.status == two.status == "completed"
    assert one.started_at < two.ended_at and two.started_at < one.ended_at  # the two time spans overlap
