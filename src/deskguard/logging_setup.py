"""Logging for DeskGuard: one JSON object per line, ready for Datadog.

Every line carries a timestamp, severity, service name and the run_id of the run that wrote it.
Callers can add the agent or tool involved with `extra={"agent": "triage"}`.
Anything that looks like a secret from the environment is removed before a line is written.
"""

import json
import sys
import logging
import os
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

SERVICE_NAME = "deskguard"
LOG_FILE_NAME = "deskguard.log"

# Optional fields a caller may pass with `extra=...`; they are copied into the JSON line when present.
CONTEXT_FIELDS = ("agent", "tool", "duration_ms", "status")

_SECRET_NAME_PARTS = ("KEY", "SECRET", "TOKEN", "PASSWORD")
_MIN_SECRET_LENGTH = 8  # shorter values (e.g. a host name) would blank out ordinary words
_REDACTED = "[REDACTED]"

# A ContextVar (not a global) so concurrent agent tasks started inside one run still see that run's ID.
_run_id: ContextVar[str] = ContextVar("deskguard_run_id", default="-")


def new_run_id() -> str:
    """A short unique ID that names one DeskGuard run in logs, metrics context and traces."""
    return uuid.uuid4().hex[:12]


def set_run_id(run_id: str) -> None:
    _run_id.set(run_id)


def get_run_id() -> str:
    return _run_id.get()


def redact(text: str) -> str:
    """Replace the value of any secret-looking environment variable (key, token, secret, password)."""
    for name, value in os.environ.items():
        if len(value) >= _MIN_SECRET_LENGTH and any(part in name.upper() for part in _SECRET_NAME_PARTS):
            text = text.replace(value, _REDACTED)
    return text


class RunIdFilter(logging.Filter):
    """Stamps the current run_id onto each record at the moment it is logged."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = get_run_id()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "service": SERVICE_NAME,
            "logger": record.name,
            "run_id": getattr(record, "run_id", get_run_id()),
            "message": redact(record.getMessage()),
        }
        for field in CONTEXT_FIELDS:
            if hasattr(record, field):
                entry[field] = getattr(record, field)
        if record.exc_info:
            entry["exception"] = redact(self.formatException(record.exc_info))
        return json.dumps(entry, ensure_ascii=False)


class ConsoleFormatter(logging.Formatter):
    """A readable one-line version of a log record for the screen: time, who (agent and tool), and what happened.
    The log file and Datadog keep the full JSON; this is only for people watching a run."""

    def __init__(self, color: bool = False) -> None:
        super().__init__()
        self._color = color

    def format(self, record: logging.LogRecord) -> str:
        from deskguard.style import paint
        clock = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        who = " / ".join(str(getattr(record, field)) for field in ("agent", "tool") if hasattr(record, field)) or record.name
        severe = record.levelno >= logging.ERROR
        mark = paint("✗" if severe else "!", "bright_red" if severe else "bright_yellow", enabled=self._color)
        text = f"  {mark} {paint(clock, 'dim', enabled=self._color)}  {paint(who.ljust(34), 'bold', enabled=self._color)} {redact(record.getMessage())}"
        if record.exc_info:
            text += "\n" + redact(self.formatException(record.exc_info))
        return text


def build_json_handler(stream: TextIO) -> logging.StreamHandler:
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RunIdFilter())
    return handler


def configure_logging(level: str = "INFO", log_dir: Path = Path("logs"), console_level: str | None = None) -> Path:
    """Write JSON log lines to logs/deskguard.log and a quieter copy to the console. Returns the log file path.

    The file always receives everything at `level`; `console_level` keeps an interactive screen readable."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / LOG_FILE_NAME

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(JsonFormatter())
    file_handler.addFilter(RunIdFilter())

    from deskguard.style import color_enabled
    console = logging.StreamHandler()  # stderr by default
    console.setFormatter(ConsoleFormatter(color_enabled(sys.stderr)))
    console.addFilter(RunIdFilter())
    console.setLevel(console_level or level)

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)
    root.addHandler(file_handler)
    root.addHandler(console)

    logging.getLogger(__name__).info("Logging configured at level %s, writing to %s", level, log_path)
    return log_path
