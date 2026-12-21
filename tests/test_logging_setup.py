import io
import json
import logging

import pytest

from deskguard.logging_setup import build_json_handler, set_run_id


@pytest.fixture
def captured_lines():
    """Attach a JSON handler to an isolated logger and return a function that reads the lines it wrote."""
    stream = io.StringIO()
    logger = logging.getLogger("deskguard.test")
    logger.handlers.clear()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(build_json_handler(stream))

    def read() -> list[dict]:
        return [json.loads(line) for line in stream.getvalue().splitlines()]

    yield logger, read
    logger.handlers.clear()


def test_each_log_line_is_json_with_timestamp_level_service_run_id_and_the_agent_and_tool_involved(captured_lines):
    logger, read = captured_lines
    set_run_id("run-abc123")

    logger.warning("log search timed out", extra={"agent": "incident_analyst", "tool": "search_logs"})

    [line] = read()
    assert line["level"] == "WARNING"
    assert line["service"] == "deskguard"
    assert line["run_id"] == "run-abc123"
    assert line["agent"] == "incident_analyst"
    assert line["tool"] == "search_logs"
    assert line["message"] == "log search timed out"
    assert line["timestamp"].endswith("+00:00")


def test_exception_details_are_included_so_a_failure_can_be_diagnosed_from_the_log_alone(captured_lines):
    logger, read = captured_lines

    try:
        raise ValueError("boom")
    except ValueError:
        logger.exception("tool call failed")

    [line] = read()
    assert "ValueError: boom" in line["exception"]


def test_secret_values_from_the_environment_never_reach_the_log_even_inside_an_exception(captured_lines, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-super-secret-value")
    logger, read = captured_lines

    try:
        raise RuntimeError("request failed with key sk-or-super-secret-value")
    except RuntimeError:
        logger.exception("calling model with sk-or-super-secret-value")

    [line] = read()
    assert "sk-or-super-secret-value" not in json.dumps(line)
    assert "[REDACTED]" in line["message"]
