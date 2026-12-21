"""Sends DeskGuard's structured logs to Datadog over HTTP (the logs intake of the account's own site, e.g. us5).

Each entry carries timestamp, severity (status), service, the run_id, and the agent or tool involved. Entries are sent in
batches from a background thread so logging never slows an agent down, and a Datadog problem never breaks a run: failures
are reported once on stderr and the entries are dropped. The API key travels only in a request header."""

import json
import logging
import queue
import sys
import threading

import httpx

from deskguard.logging_setup import JsonFormatter, RunIdFilter, SERVICE_NAME

STATUS = {"DEBUG": "debug", "INFO": "info", "WARNING": "warn", "ERROR": "error", "CRITICAL": "critical"}
_STOP = object()


class DatadogLogHandler(logging.Handler):
    def __init__(self, api_key: str, site: str = "us5.datadoghq.com", *, batch_size: int = 50, flush_seconds: float = 2.0,
                 tags: str = "env:dev,app:deskguard", transport: httpx.BaseTransport | None = None) -> None:
        super().__init__(level=logging.INFO)
        self.addFilter(RunIdFilter())
        self._url = f"https://http-intake.logs.{site}/api/v2/logs"
        self._headers = {"DD-API-KEY": api_key, "Content-Type": "application/json"}  # the key is only ever sent as a header
        self._batch_size, self._flush_seconds, self._tags = batch_size, flush_seconds, tags
        self._http = httpx.Client(timeout=10.0, transport=transport)
        self._formatter = JsonFormatter()
        self._queue: queue.Queue = queue.Queue()
        self._warned = False
        self.sent = 0
        self._worker = threading.Thread(target=self._run, name="datadog-log-sender", daemon=True)
        self._worker.start()

    def filter(self, record: logging.LogRecord) -> bool:
        # Our own logs always go; other libraries only when they report a problem, so request chatter stays out.
        return super().filter(record) and (record.name.startswith("deskguard") or record.levelno >= logging.WARNING)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            entry = json.loads(self._formatter.format(record))  # redacted, with run_id and agent/tool/duration when present
            entry.update({"ddsource": "deskguard", "ddtags": self._tags, "hostname": "deskguard-cli",
                          "status": STATUS.get(record.levelname, "info"), "service": SERVICE_NAME})
            self._queue.put(entry)
        except Exception:
            self.handleError(record)

    def _run(self) -> None:
        batch: list[dict] = []
        while True:
            try:
                item = self._queue.get(timeout=self._flush_seconds)
            except queue.Empty:
                item = None
            if item is _STOP:
                self._send(batch)
                return
            if item is not None:
                batch.append(item)
            if batch and (item is None or len(batch) >= self._batch_size):
                self._send(batch)
                batch = []

    def _send(self, batch: list[dict]) -> None:
        for first in range(0, len(batch), self._batch_size):
            part = batch[first:first + self._batch_size]
            try:
                response = self._http.post(self._url, headers=self._headers, content=json.dumps(part))
                if response.status_code >= 300:
                    self._warn(f"HTTP {response.status_code}")
                else:
                    self.sent += len(part)
            except Exception as problem:
                self._warn(type(problem).__name__)

    def _warn(self, reason: str) -> None:
        if not self._warned:
            self._warned = True
            print(f"DeskGuard: could not send logs to Datadog ({reason}); further log problems are not repeated", file=sys.stderr)

    def close(self) -> None:
        """Send everything still waiting, then stop the sender."""
        if self._worker.is_alive():
            self._queue.put(_STOP)
            self._worker.join(timeout=15)
        self._http.close()
        super().close()
