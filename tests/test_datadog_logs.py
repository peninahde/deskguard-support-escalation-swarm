"""The Datadog log handler against a fake intake (an in-memory HTTP transport): nothing leaves the machine."""

import json
import logging

import httpx

from deskguard.datadog_logs import DatadogLogHandler
from deskguard.logging_setup import set_run_id

API_KEY = "dd-api-key-0123456789abcdef"


class Intake(httpx.BaseTransport):
    def __init__(self, status=202, fail=False):
        self.requests, self.status, self.fail = [], status, fail

    def handle_request(self, request):
        if self.fail:
            raise httpx.ConnectError("no network")
        self.requests.append(request)
        return httpx.Response(self.status, json={})

    def entries(self):
        return [entry for request in self.requests for entry in json.loads(request.content)]


def logger_with(intake, **options):
    handler = DatadogLogHandler(API_KEY, "us5.datadoghq.com", transport=intake, flush_seconds=0.05, **options)
    logger = logging.getLogger(f"deskguard.test.{id(handler)}")
    logger.handlers, logger.propagate = [handler], False
    logger.setLevel(logging.DEBUG)
    return logger, handler


def test_an_entry_carries_timestamp_severity_service_run_id_and_the_agent_or_tool():
    intake = Intake()
    logger, handler = logger_with(intake)
    set_run_id("run42")

    logger.info("tool call ok", extra={"agent": "incident_analyst", "tool": "search_service_logs", "duration_ms": 12, "status": "ok"})
    logger.error("model call failed")
    handler.close()

    ok, failed = intake.entries()
    assert (ok["status"], ok["service"], ok["run_id"], ok["agent"], ok["tool"], ok["duration_ms"]) == (
        "info", "deskguard", "run42", "incident_analyst", "search_service_logs", 12)
    assert "timestamp" in ok and ok["ddsource"] == "deskguard" and ok["message"] == "tool call ok"
    assert failed["status"] == "error" and failed["run_id"] == "run42"
    assert str(intake.requests[0].url) == "https://http-intake.logs.us5.datadoghq.com/api/v2/logs"


def test_the_api_key_is_only_in_the_header_and_secrets_in_messages_are_redacted(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-super-secret-value-123")
    intake = Intake()
    logger, handler = logger_with(intake)

    logger.warning("failed with key sk-or-super-secret-value-123")
    handler.close()

    request = intake.requests[0]
    assert request.headers["DD-API-KEY"] == API_KEY
    assert API_KEY not in request.content.decode() and "sk-or-super-secret-value-123" not in request.content.decode()


def test_many_entries_are_sent_in_batches_no_larger_than_the_batch_size_and_closing_sends_the_rest():
    intake = Intake()
    logger, handler = logger_with(intake, batch_size=50)

    for number in range(120):
        logger.info("entry %d", number, extra={"agent": "triage"})
    handler.close()

    assert len(intake.entries()) == 120 and max(len(json.loads(r.content)) for r in intake.requests) <= 50


def test_a_datadog_problem_never_breaks_the_program_and_is_reported_only_once(capsys):
    logger, handler = logger_with(Intake(fail=True))

    for _ in range(5):
        logger.info("hello")
        handler.flush()
    handler.close()

    assert capsys.readouterr().err.count("could not send logs to Datadog") == 1


def test_other_libraries_are_forwarded_only_when_they_report_a_problem():
    intake = Intake()
    handler = DatadogLogHandler(API_KEY, transport=intake, flush_seconds=0.05)
    noisy = logging.getLogger("httpx")
    noisy.handlers, noisy.propagate = [handler], False
    noisy.setLevel(logging.DEBUG)

    noisy.info("HTTP Request: POST https://openrouter.ai/api/v1/chat/completions")
    noisy.warning("connection trouble")
    handler.close()

    assert [entry["message"] for entry in intake.entries()] == ["connection trouble"]
