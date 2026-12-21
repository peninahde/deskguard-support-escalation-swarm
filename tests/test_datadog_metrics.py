"""Metrics sent to Datadog when a run ends, checked against a fake intake: nothing leaves the machine."""

import asyncio
import json

import httpx
from oracle_model import OracleModel

from deskguard.datadog_metrics import DatadogMetrics, series_for_run
from deskguard.runner import RunConfig, run_swarm

API_KEY = "dd-api-key-0123456789abcdef"


class Intake(httpx.BaseTransport):
    def __init__(self, status=202):
        self.requests, self.status = [], status

    def handle_request(self, request):
        self.requests.append(request)
        return httpx.Response(self.status, json={})


def run(scenario="payment_outage", **options):
    metrics = DatadogMetrics(API_KEY, "us5.datadoghq.com", transport=(intake := Intake()))
    result = asyncio.run(run_swarm(RunConfig(scenario, "x", **options), "k", transport=OracleModel(scenario), metrics=metrics))
    return result, intake, metrics


def by_name(series):
    return {(s["metric"], tuple(s["tags"])): s["points"][0]["value"] for s in series}


def test_a_finished_run_reports_its_status_duration_calls_tokens_and_cost_with_tags_for_status_and_scenario():
    result, _, _ = run()

    series = by_name(series_for_run(result, now=1_700_000_000))

    assert series[("deskguard.runs", ("status:completed", "scenario:payment_outage"))] == 1
    assert series[("deskguard.run.duration", ("status:completed", "scenario:payment_outage"))] == result.elapsed_seconds
    assert series[("deskguard.model.calls", ("scenario:payment_outage",))] == result.calls_used
    assert series[("deskguard.model.tokens", ("scenario:payment_outage", "kind:prompt"))] == result.prompt_tokens
    assert series[("deskguard.model.cost", ("scenario:payment_outage",))] == result.cost


def test_tool_errors_are_counted_per_tool_and_a_failing_log_tool_shows_up_as_errors():
    healthy, _, _ = run()
    broken, _, _ = run(simulate_tool_failure=True)

    ok = by_name(series_for_run(healthy))
    bad = by_name(series_for_run(broken))

    assert ok[("deskguard.tool.errors", ("tool:search_service_logs", "scenario:payment_outage"))] == 0  # a quiet run is visible too
    assert bad[("deskguard.tool.errors", ("tool:search_service_logs", "scenario:payment_outage"))] == 1
    assert bad[("deskguard.tool.errors", ("tool:list_service_deploys", "scenario:payment_outage"))] == 1  # two failed calls in all
    assert bad[("deskguard.runs", ("status:failed", "scenario:payment_outage"))] == 1


def test_a_stopped_run_is_counted_under_its_own_status():
    result, _, _ = run(max_calls=4)

    assert by_name(series_for_run(result))[("deskguard.runs", ("status:stopped", "scenario:payment_outage"))] == 1


def test_no_run_id_ever_appears_in_a_tag_and_the_key_is_only_in_the_header():
    result, intake, metrics = run()

    request = intake.requests[0]
    body = request.content.decode()
    assert result.run_id not in body and API_KEY not in body and request.headers["DD-API-KEY"] == API_KEY
    assert str(request.url) == "https://api.us5.datadoghq.com/api/v2/series" and metrics.sent == len(json.loads(body)["series"])


def test_a_datadog_problem_never_fails_the_run_and_is_reported_once(capsys):
    metrics = DatadogMetrics(API_KEY, transport=Intake(status=403))

    result = asyncio.run(run_swarm(RunConfig("control_no_outage", "x"), "k", transport=OracleModel("control_no_outage"), metrics=metrics))
    metrics.record_run(result)

    assert result.status == "completed" and capsys.readouterr().err.count("could not send metrics to Datadog") == 1
