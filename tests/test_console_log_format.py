"""The screen shows one readable line per warning or error; the log file and Datadog keep the full JSON."""

import logging

from deskguard.logging_setup import ConsoleFormatter


def record(level, message, **extra):
    made = logging.LogRecord("deskguard.mcp", level, __file__, 1, message, None, None)
    made.__dict__.update(extra)
    return made


def test_a_console_line_names_the_agent_and_tool_and_says_what_happened_without_json_or_colour_codes():
    line = ConsoleFormatter(color=False).format(record(logging.ERROR, "tool call failed: log service unavailable",
                                                       agent="incident_analyst", tool="search_service_logs"))

    assert "incident_analyst / search_service_logs" in line and "tool call failed: log service unavailable" in line
    assert "{" not in line and "\x1b" not in line


def test_a_console_line_never_shows_a_secret_from_the_environment(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-this-is-a-fake-secret-value")

    line = ConsoleFormatter().format(record(logging.ERROR, "request failed with key sk-or-this-is-a-fake-secret-value"))

    assert "sk-or-this-is-a-fake-secret-value" not in line
