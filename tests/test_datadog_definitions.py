"""The Datadog dashboard and monitor definitions, and the setup code that applies them (checked against a fake Datadog API)."""

import json
import re
from pathlib import Path

import httpx
import pytest

from deskguard.datadog_setup import DatadogSetup, DatadogSetupError

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD = json.loads((ROOT / "datadog" / "dashboard.json").read_text(encoding="utf-8"))
MONITOR = json.loads((ROOT / "datadog" / "monitor.json").read_text(encoding="utf-8"))
SENT_METRICS = {"deskguard.runs", "deskguard.run.duration", "deskguard.tool.calls", "deskguard.tool.errors",
                "deskguard.model.calls", "deskguard.model.tokens", "deskguard.model.cost"}


def metric_names(query: str) -> set[str]:
    return set(re.findall(r"deskguard\.[a-z_.]+", query))


def test_the_dashboard_has_at_least_three_panels_and_every_metric_it_charts_is_one_deskguard_really_sends():
    queries = [request["q"] for widget in DASHBOARD["widgets"] for request in widget["definition"].get("requests", [])]

    assert len(DASHBOARD["widgets"]) >= 3 and "DeskGuard" in DASHBOARD["title"]
    assert set().union(*map(metric_names, queries)) <= SENT_METRICS
    assert {"deskguard.runs", "deskguard.run.duration", "deskguard.tool.errors"} <= set().union(*map(metric_names, queries))
    assert any("by {status}" in q for q in queries)  # run counts by final status


def test_the_monitor_alerts_on_tool_errors_with_a_message_that_says_how_to_find_the_run():
    assert MONITOR["type"] == "metric alert" and metric_names(MONITOR["query"]) == {"deskguard.tool.errors"}
    assert MONITOR["options"]["thresholds"]["critical"] == 0 and "run_id" in MONITOR["message"]


class FakeDatadog(httpx.BaseTransport):
    """Remembers dashboards and monitors like Datadog would; can be told to refuse everything with 403."""

    def __init__(self, forbidden=False):
        self.forbidden, self.dashboards, self.monitors, self.calls = forbidden, {}, {}, []

    def handle_request(self, request):
        self.calls.append((request.method, request.url.path))
        if self.forbidden:
            return httpx.Response(403, json={"errors": ["Forbidden"]})
        path, body = request.url.path, (json.loads(request.content) if request.content else None)
        if path == "/api/v1/dashboard" and request.method == "GET":
            return httpx.Response(200, json={"dashboards": [{"id": i, "title": d["title"]} for i, d in self.dashboards.items()]})
        if path == "/api/v1/dashboard" and request.method == "POST":
            self.dashboards["abc-123"] = {**body, "id": "abc-123", "author_handle": "someone@example.com", "url": "/dashboard/abc-123"}
            return httpx.Response(200, json=self.dashboards["abc-123"])
        if path.startswith("/api/v1/dashboard/"):
            key = path.rsplit("/", 1)[1]
            if request.method == "PUT":
                self.dashboards[key] = {**self.dashboards[key], **body}
            return httpx.Response(200, json=self.dashboards[key])
        if path == "/api/v1/monitor" and request.method == "GET":
            return httpx.Response(200, json=[{"id": i, "name": m["name"]} for i, m in self.monitors.items()])
        if path == "/api/v1/monitor" and request.method == "POST":
            self.monitors[777] = {**body, "id": 777, "creator": {"email": "someone@example.com"}, "overall_state": "No Data"}
            return httpx.Response(200, json=self.monitors[777])
        key = int(path.rsplit("/", 1)[1])
        if request.method == "PUT":
            self.monitors[key] = {**self.monitors[key], **body}
        return httpx.Response(200, json=self.monitors[key])


def setup_with(fake):
    return DatadogSetup("api-key", "app-key", transport=fake)


def test_applying_creates_the_dashboard_and_monitor_the_first_time_and_updates_the_same_ones_the_second_time():
    fake = FakeDatadog()
    setup = setup_with(fake)

    first = (setup.apply_dashboard(), setup.apply_monitor())
    second = (setup.apply_dashboard(), setup.apply_monitor())

    assert [action for action, _ in first] == ["created", "created"] and [action for action, _ in second] == ["updated", "updated"]
    assert len(fake.dashboards) == 1 and len(fake.monitors) == 1
    assert first[0][1] == "https://app.us5.datadoghq.com/dashboard/abc-123" and first[1][1].endswith("/monitors/777")


def test_exported_files_keep_the_definition_but_drop_author_and_other_personal_fields(tmp_path):
    fake = FakeDatadog()
    setup = setup_with(fake)
    setup.apply_dashboard()
    setup.apply_monitor()

    written = setup.export(tmp_path)

    exported = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in written}
    assert exported["dashboard"]["title"] == DASHBOARD["title"] and exported["monitor"]["query"] == MONITOR["query"]
    assert "someone@example.com" not in "".join(path.read_text(encoding="utf-8") for path in written)


def test_a_missing_permission_is_explained_with_the_scopes_to_add_and_exporting_before_setup_is_refused():
    with pytest.raises(DatadogSetupError, match="dashboards_read/write, monitors_read/write"):
        setup_with(FakeDatadog(forbidden=True)).apply_dashboard()

    with pytest.raises(DatadogSetupError, match="run the setup first"):
        setup_with(FakeDatadog()).export(Path("unused"))
