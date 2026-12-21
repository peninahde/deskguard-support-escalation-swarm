"""Sends DeskGuard's metrics to Datadog when a run ends (the metrics API of the account's own site, e.g. us5).

Metrics (tags never contain a run id, because every distinct tag value creates a separate time series):
  deskguard.runs          count  1 per run,                   tags: status, scenario
  deskguard.run.duration  gauge  seconds the run took,        tags: status, scenario
  deskguard.tool.calls    count  MCP tool calls in the run,   tags: tool, scenario
  deskguard.tool.errors   count  failed MCP tool calls,       tags: tool, scenario   (sent as 0 too, so a quiet run is visible)
  deskguard.model.calls   count  model calls used,            tags: scenario
  deskguard.model.tokens  count  tokens used,                 tags: scenario, kind (prompt or completion)
  deskguard.model.cost    count  cost in US dollars,          tags: scenario
A Datadog problem never breaks a run: it is reported once on stderr and the metrics for that run are dropped."""

import sys
import time

import httpx

COUNT, GAUGE = 1, 3  # Datadog metric type codes
INTERVAL_SECONDS = 10  # the interval a count covers


def _point(metric: str, kind: int, value: float, tags: list[str], now: int) -> dict:
    series = {"metric": metric, "type": kind, "points": [{"timestamp": now, "value": float(value)}], "tags": tags}
    if kind == COUNT:
        series["interval"] = INTERVAL_SECONDS
    return series


def series_for_run(result, now: int | None = None) -> list[dict]:
    """The metrics for one finished run, built only from its result."""
    now = now or int(time.time())
    scenario = f"scenario:{result.scenario}"
    by_status = [f"status:{result.status}", scenario]
    series = [_point("deskguard.runs", COUNT, 1, by_status, now),
              _point("deskguard.run.duration", GAUGE, result.elapsed_seconds, by_status, now),
              _point("deskguard.model.calls", COUNT, result.calls_used, [scenario], now),
              _point("deskguard.model.tokens", COUNT, result.prompt_tokens, [scenario, "kind:prompt"], now),
              _point("deskguard.model.tokens", COUNT, result.completion_tokens, [scenario, "kind:completion"], now),
              _point("deskguard.model.cost", COUNT, result.cost, [scenario], now)]
    tools = sorted({call["tool"] for call in result.tool_calls})
    for tool in tools:
        calls = [call for call in result.tool_calls if call["tool"] == tool]
        tags = [f"tool:{tool}", scenario]
        series.append(_point("deskguard.tool.calls", COUNT, len(calls), tags, now))
        series.append(_point("deskguard.tool.errors", COUNT, sum(not call["ok"] for call in calls), tags, now))
    return series


class DatadogMetrics:
    def __init__(self, api_key: str, site: str = "us5.datadoghq.com", transport: httpx.BaseTransport | None = None) -> None:
        self._url = f"https://api.{site}/api/v2/series"
        self._headers = {"DD-API-KEY": api_key, "Content-Type": "application/json"}  # the key is only ever sent as a header
        self._transport = transport
        self._warned = False
        self.sent = 0

    def record_run(self, result) -> bool:
        """Send this run's metrics. Returns whether Datadog accepted them."""
        series = series_for_run(result)
        try:
            with httpx.Client(timeout=10.0, transport=self._transport) as http:
                response = http.post(self._url, headers=self._headers, json={"series": series})
            if response.status_code < 300:
                self.sent += len(series)
                return True
            self._warn(f"HTTP {response.status_code}")
        except Exception as problem:
            self._warn(type(problem).__name__)
        return False

    def _warn(self, reason: str) -> None:
        if not self._warned:
            self._warned = True
            print(f"DeskGuard: could not send metrics to Datadog ({reason}); further metric problems are not repeated", file=sys.stderr)
