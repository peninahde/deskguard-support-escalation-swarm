"""Creates (or updates) DeskGuard's Datadog dashboard and monitor from the JSON files in datadog/, and exports the live versions.

Running it twice changes nothing new: items are found by their title or name and updated in place. Exported files have
personal fields (author names and handles) removed, so they are safe to commit."""

import json
from pathlib import Path

import httpx

DATADOG_DIR = Path(__file__).resolve().parents[2] / "datadog"
PERSONAL_FIELDS = ("author_handle", "author_name", "creator", "created", "created_at", "modified", "modified_at", "url",
                   "deleted", "restricted_roles", "overall_state", "overall_state_modified", "multi", "matching_downtimes")


class DatadogSetupError(Exception):
    """Datadog refused a request; the message says what to fix."""


class DatadogSetup:
    def __init__(self, api_key: str, app_key: str, site: str = "us5.datadoghq.com", transport: httpx.BaseTransport | None = None,
                 directory: Path = DATADOG_DIR) -> None:
        self._base, self._site, self._directory = f"https://api.{site}", site, directory
        self._http = httpx.Client(timeout=30.0, transport=transport, headers={"DD-API-KEY": api_key, "DD-APPLICATION-KEY": app_key})

    def _call(self, method: str, path: str, **options):
        response = self._http.request(method, self._base + path, **options)
        if response.status_code == 403:
            raise DatadogSetupError(f"Datadog refused {method} {path}: the application key lacks a permission (403). "
                                    "Add the scopes dashboards_read/write, monitors_read/write to the key.")
        if response.status_code >= 300:
            raise DatadogSetupError(f"Datadog answered {response.status_code} for {method} {path}: {response.text[:200]}")
        return response.json()

    def _load(self, name: str) -> dict:
        return json.loads((self._directory / f"{name}.json").read_text(encoding="utf-8"))

    def find_dashboard(self, title: str) -> str | None:
        return next((d["id"] for d in self._call("GET", "/api/v1/dashboard")["dashboards"] if d["title"] == title), None)

    def find_monitor(self, name: str) -> str | None:
        return next((str(m["id"]) for m in self._call("GET", "/api/v1/monitor", params={"name": name}) if m["name"] == name), None)

    def apply_dashboard(self) -> tuple[str, str]:
        definition = self._load("dashboard")
        existing = self.find_dashboard(definition["title"])
        saved = (self._call("PUT", f"/api/v1/dashboard/{existing}", json=definition) if existing
                 else self._call("POST", "/api/v1/dashboard", json=definition))
        return ("updated" if existing else "created"), f"https://app.{self._site}/dashboard/{saved['id']}"

    def apply_monitor(self) -> tuple[str, str]:
        definition = self._load("monitor")
        existing = self.find_monitor(definition["name"])
        saved = (self._call("PUT", f"/api/v1/monitor/{existing}", json=definition) if existing
                 else self._call("POST", "/api/v1/monitor", json=definition))
        return ("updated" if existing else "created"), f"https://app.{self._site}/monitors/{saved['id']}"

    def export(self, folder: Path | None = None) -> list[Path]:
        """Save the live dashboard and monitor as JSON, without personal fields."""
        folder = folder or self._directory / "exported"
        written = []
        dashboard_id = self.find_dashboard(self._load("dashboard")["title"])
        monitor_id = self.find_monitor(self._load("monitor")["name"])
        if not dashboard_id or not monitor_id:
            raise DatadogSetupError("Nothing to export yet: run the setup first so the dashboard and monitor exist")
        folder.mkdir(parents=True, exist_ok=True)  # only once there is something to write
        for name, live in (("dashboard", self._call("GET", f"/api/v1/dashboard/{dashboard_id}")),
                           ("monitor", self._call("GET", f"/api/v1/monitor/{monitor_id}"))):
            clean = {key: value for key, value in live.items() if key not in PERSONAL_FIELDS}
            path = folder / f"{name}.json"
            path.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            written.append(path)
        return written

    def close(self) -> None:
        self._http.close()
