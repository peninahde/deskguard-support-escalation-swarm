"""The two lookups the MCP server offers an agent: search the service logs and list deploys."""

from datetime import datetime

LEVELS = ("INFO", "WARN", "ERROR")
MAX_LIMIT = 50


def _time(name: str, value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError as problem:
        raise ValueError(f"{name} must be an ISO 8601 time such as 2026-03-12T09:15:00Z, got {value!r}") from problem


def _window(start: str | None, end: str | None):
    start_time, end_time = _time("start", start), _time("end", end)
    if start_time and end_time and start_time >= end_time:
        raise ValueError("start must be earlier than end")
    return start_time, end_time


def search_logs(logs: list[dict], service: str | None = None, level: str | None = None, code: str | None = None,
                text: str | None = None, start: str | None = None, end: str | None = None, limit: int = 20) -> dict:
    """Filter log lines (all filters must match; start is included, end is excluded) and summarise what matched."""
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LIMIT}, got {limit}")
    if level is not None and level.upper() not in LEVELS:
        raise ValueError(f"level must be one of {', '.join(LEVELS)}, got {level!r}")
    start_time, end_time = _window(start, end)

    matches = [entry for entry in logs
               if (service is None or entry["service"] == service)
               and (level is None or entry["level"] == level.upper())
               and (code is None or entry["code"] == code)
               and (text is None or text.lower() in entry["message"].lower())
               and (start_time is None or datetime.fromisoformat(entry["ts"]) >= start_time)
               and (end_time is None or datetime.fromisoformat(entry["ts"]) < end_time)]
    matches.sort(key=lambda entry: (entry["ts"], entry["id"]))

    groups: dict[tuple, dict] = {}
    for entry in matches:
        group = groups.setdefault((entry["service"], entry["code"], entry["level"]),
                                  {"service": entry["service"], "level": entry["level"], "code": entry["code"], "count": 0,
                                   "first_seen": entry["ts"], "last_seen": entry["ts"]})
        group["count"] += 1
        group["last_seen"] = entry["ts"]
    summary = sorted(groups.values(), key=lambda group: (group["first_seen"], group["service"]))
    return {"total_matches": len(matches), "returned": min(len(matches), limit), "truncated": len(matches) > limit,
            "matches": matches[:limit], "summary": summary}


def list_deploys(deploys: list[dict], service: str | None = None, start: str | None = None, end: str | None = None) -> list[dict]:
    """Deploys in time order, optionally for one service and a time window (start included, end excluded)."""
    start_time, end_time = _window(start, end)
    chosen = [deploy for deploy in deploys
              if (service is None or deploy["service"] == service)
              and (start_time is None or datetime.fromisoformat(deploy["ts"]) >= start_time)
              and (end_time is None or datetime.fromisoformat(deploy["ts"]) < end_time)]
    return sorted(chosen, key=lambda deploy: (deploy["ts"], deploy["id"]))
