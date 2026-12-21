"""The comparison loop and the results table. Runners are plain fakes, so no model, no network and no framework is involved."""

import asyncio

import pytest

from deskguard.comparison.common import ComparisonRow
from deskguard.comparison.table import format_markdown, format_table, run_comparison


def row(framework, scenario, success=True, status="completed", calls=6, seconds=8.4, prompt=10000, completion=5191, reason="ok"):
    return ComparisonRow(framework=framework, scenario=scenario, success=success, status=status, reason=reason, model_calls=calls,
                         call_limit=60, seconds=seconds, prompt_tokens=prompt, completion_tokens=completion, cost=0.002)


def fake_runner(framework, log=None):
    async def run(scenario):
        if log is not None:
            log.append((framework, scenario))
        return row(framework, scenario)
    return run


def compare(inputs, runners):
    return asyncio.run(run_comparison(inputs, runners))


def test_there_is_exactly_one_row_per_input_and_framework_ordered_by_input_then_framework():
    rows = compare(["payment_outage", "login_outage"], {"langgraph": fake_runner("langgraph"), "crewai": fake_runner("crewai")})

    assert [(r.scenario, r.framework) for r in rows] == [("payment_outage", "langgraph"), ("payment_outage", "crewai"),
                                                         ("login_outage", "langgraph"), ("login_outage", "crewai")]


def test_each_runner_is_called_once_for_each_input_and_only_with_that_input():
    log = []

    compare(["payment_outage", "login_outage"], {"langgraph": fake_runner("langgraph", log), "crewai": fake_runner("crewai", log)})

    assert sorted(log) == [("crewai", "login_outage"), ("crewai", "payment_outage"),
                           ("langgraph", "login_outage"), ("langgraph", "payment_outage")]


def test_runs_happen_one_after_another_never_at_the_same_time_so_their_timings_do_not_disturb_each_other():
    running, overlaps = [], []

    def slow_runner(framework):
        async def run(scenario):
            overlaps.append(len(running))
            running.append(scenario)
            await asyncio.sleep(0.01)
            running.remove(scenario)
            return row(framework, scenario)
        return run

    compare(["payment_outage", "login_outage"], {"langgraph": slow_runner("langgraph"), "crewai": slow_runner("crewai")})

    assert overlaps == [0, 0, 0, 0]


def test_a_runner_that_crashes_becomes_a_failed_row_with_the_reason_and_the_other_runs_still_happen(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret-123")  # a secret the app knows about, so redaction applies
    async def crashing(scenario):
        raise RuntimeError("boom with key sk-or-secret-123")

    rows = compare(["payment_outage", "login_outage"], {"langgraph": crashing, "crewai": fake_runner("crewai")})

    crashed = [r for r in rows if r.framework == "langgraph"]
    assert len(rows) == 4 and all(not r.success and r.status == "failed" and "RuntimeError" in r.reason for r in crashed)
    assert all("sk-or-secret-123" not in r.reason for r in crashed)  # secrets are removed from the reason
    assert all(r.success for r in rows if r.framework == "crewai")


@pytest.mark.parametrize("inputs, runners", [([], {"crewai": fake_runner("crewai")}), (["payment_outage"], {})])
def test_asking_for_no_inputs_or_no_frameworks_is_refused_instead_of_printing_an_empty_table(inputs, runners):
    with pytest.raises(ValueError):
        compare(inputs, runners)


def test_the_table_has_a_header_and_one_line_per_row_with_success_calls_time_and_tokens():
    table = format_table([row("langgraph", "payment_outage"), row("crewai", "payment_outage", calls=5, seconds=15.07, prompt=17000, completion=3918)])

    header, *lines = table.splitlines()
    for column in ("Input", "Framework", "Success", "Model calls", "Time (s)", "Tokens"):
        assert column in header
    assert len(lines) == 2 and "payment_outage" in lines[0] and "langgraph" in lines[0] and "crewai" in lines[1]
    assert "yes" in lines[0] and " 6 " in lines[0] + " " and "8.4" in lines[0] and "15,191" in lines[0]
    assert "15.1" in lines[1] and "20,918" in lines[1]


def test_a_failed_or_stopped_row_says_no_and_shows_its_status_so_it_cannot_be_mistaken_for_a_success():
    table = format_table([row("langgraph", "payment_outage", success=False, status="stopped", calls=2),
                          row("crewai", "login_outage", success=False, status="failed")])

    stopped, failed = table.splitlines()[1:]
    assert "no" in stopped and "stopped" in stopped and "no" in failed and "failed" in failed


def test_the_markdown_version_is_a_pipe_table_with_a_separator_row_and_the_same_values():
    markdown = format_markdown([row("langgraph", "payment_outage"), row("crewai", "payment_outage", success=False, status="failed")])

    header, separator, first, second = markdown.splitlines()
    assert header.startswith("| Input") and set(separator.replace("|", "").replace(" ", "")) == {"-"}
    assert first.count("|") == header.count("|") == second.count("|")
    assert "payment_outage" in first and "15,191" in first and "failed" in second
