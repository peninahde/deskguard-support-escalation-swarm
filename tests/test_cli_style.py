"""How the command line looks: the welcome page, colour only on a terminal, and a summary whose columns stay aligned."""

import datetime
import re

import pytest

from deskguard.comparison.common import ComparisonRow
from deskguard.comparison.table import format_table
from deskguard.report import TEAM, format_summary, greeting, welcome
from deskguard.runner import RunResult
from deskguard.style import color_enabled, paint

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def result(**changes):
    fields = dict(run_id="abc123", scenario="payment_outage", task="Handle today's tickets", status="completed", reason="", passed=True,
                  check_reasons=[], calls_used=27, call_limit=60, started_at="2026-03-12T09:00:00.000+00:00",
                  ended_at="2026-03-12T09:01:00.000+00:00", elapsed_seconds=60.0, prompt_tokens=50000, completion_tokens=14000, cost=0.012,
                  usage_by_agent={}, summary={"tickets": 30, "replies": 20, "escalations": 10, "incident_declared": False},
                  handoffs=[{"from_agent": "pattern_detector", "to_agent": "incident_analyst", "discovered": "word " * 80,
                             "info": {"ticket_ids": ["T-1"]}}])
    fields.update(changes)
    return RunResult(**fields)


def test_the_welcome_page_greets_by_time_of_day_and_introduces_every_agent_and_scenario():
    morning, evening = datetime.datetime(2026, 3, 12, 9), datetime.datetime(2026, 3, 12, 20)

    page = welcome(["payment_outage", "control_no_outage"], now=morning)

    assert greeting(morning) == "Good morning" and greeting(evening) == "Good evening" and "Good morning, and welcome to DeskGuard" in page
    assert all(name in page for name, _ in TEAM) and "payment_outage" in page and "control_no_outage" in page and "deskguard interactive" in page


def test_plain_output_has_no_colour_codes_and_coloured_output_does():
    plain, coloured = welcome(["payment_outage"], color=False), welcome(["payment_outage"], color=True)

    assert not ANSI.search(plain) and not ANSI.search(format_summary(result())) and ANSI.search(coloured)
    assert ANSI.sub("", coloured) == plain  # colour never changes the words or the spacing


def test_colour_is_used_only_on_a_terminal_unless_forced_and_never_when_no_color_is_set(monkeypatch):
    class Stream:
        def __init__(self, tty): self.tty = tty
        def isatty(self): return self.tty
    for name in ("NO_COLOR", "FORCE_COLOR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM", "xterm")

    assert color_enabled(Stream(True)) and not color_enabled(Stream(False))
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert color_enabled(Stream(False))
    monkeypatch.setenv("NO_COLOR", "1")
    assert not color_enabled(Stream(True))


def test_long_values_wrap_under_themselves_so_every_value_starts_in_the_same_column():
    lines = format_summary(result(), width=80).splitlines()

    handoff = lines.index(next(line for line in lines if line.startswith("Handoff:")))
    wrapped = [line for line in lines[handoff + 1:] if line.startswith(" " * 13) and line.strip()]
    assert wrapped and all(len(line) <= 80 for line in lines) and all(not line[13].isspace() for line in wrapped)


def test_a_failed_run_does_not_print_the_same_reason_twice_but_a_stopped_run_still_says_why_it_stopped():
    failed = format_summary(result(status="failed", passed=False, reason="Incident: no cause", check_reasons=["Incident: no cause"]))
    stopped = format_summary(result(status="stopped", passed=False, reason="model-call limit of 4 reached", check_reasons=["Incident result is missing"]))

    assert failed.count("Incident: no cause") == 1 and "Status:      FAILED\n" in failed
    assert "Status:      STOPPED  (model-call limit of 4 reached)" in stopped


def test_the_comparison_table_keeps_its_columns_aligned_when_coloured():
    rows = [ComparisonRow("langgraph", "payment_outage", True, "completed", "", 6, 60, 8.6, 10000, 3954, 0.002),
            ComparisonRow("crewai", "login_outage", False, "failed", "", 5, 60, 12.8, 15000, 4814, 0.003)]

    assert ANSI.sub("", format_table(rows, color=True)) == format_table(rows)
    assert ANSI.search(format_table(rows, color=True)) and paint("x", "red", enabled=False) == "x"
