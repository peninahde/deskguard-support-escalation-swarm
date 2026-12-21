"""DeskGuard's own MCP server: lets an agent search service logs and list deploys for one scenario.

Run over stdio:  python -m deskguard.mcp_server --scenario payment_outage
Set DESKGUARD_SIMULATE_TOOL_FAILURE=1 to make every tool fail (used to test failure handling and the alert)."""

import argparse
import json
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from deskguard.log_tools import list_deploys, search_logs

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "scenarios"
SIMULATE_FAILURE_VARIABLE = "DESKGUARD_SIMULATE_TOOL_FAILURE"


def load_scenario_data(scenario: str, data_dir: Path = DATA_DIR) -> tuple[list[dict], list[dict]]:
    folder = data_dir / scenario
    if not folder.is_dir():
        raise FileNotFoundError(f"Unknown scenario {scenario!r}; expected a folder in {data_dir}")
    logs = [json.loads(line) for line in (folder / "logs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    deploys = json.loads((folder / "deploys.json").read_text(encoding="utf-8"))
    return logs, deploys


def _fail_if_simulated() -> None:
    if os.environ.get(SIMULATE_FAILURE_VARIABLE) == "1":
        raise ToolError("Simulated tool failure: the log service is unavailable")


def _explain_bad_arguments(lookup, *args, **kwargs):
    """Run a lookup; turn a rejected argument into a tool error whose text tells the agent what to fix."""
    try:
        return lookup(*args, **kwargs)
    except ValueError as problem:
        raise ToolError(str(problem)) from problem


def build_server(logs: list[dict], deploys: list[dict]) -> MCPServer:
    server = MCPServer("deskguard-logs", log_level="WARNING")  # the server's own INFO chatter would clutter the screen

    @server.tool()
    def search_service_logs(service: str | None = None, level: str | None = None, code: str | None = None,
                            text: str | None = None, start: str | None = None, end: str | None = None,
                            limit: int = 20) -> dict:
        """Search service logs. All filters are optional and combine. level is INFO, WARN or ERROR; start/end are ISO 8601
        times (start included, end excluded); limit is 1-50. Returns the earliest matching lines, the total, and a summary
        grouped by service and error code in order of first appearance."""
        _fail_if_simulated()
        return _explain_bad_arguments(search_logs, logs, service=service, level=level, code=code, text=text, start=start, end=end, limit=limit)

    @server.tool()
    def list_service_deploys(service: str | None = None, start: str | None = None, end: str | None = None) -> list[dict]:
        """List deploys in time order, optionally for one service and an ISO 8601 time window (start included, end excluded)."""
        _fail_if_simulated()
        return _explain_bad_arguments(list_deploys, deploys, service=service, start=start, end=end)

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="DeskGuard log MCP server (stdio)")
    parser.add_argument("--scenario", required=True, help="scenario folder name under data/scenarios")
    arguments = parser.parse_args()
    logs, deploys = load_scenario_data(arguments.scenario)
    build_server(logs, deploys).run("stdio")


if __name__ == "__main__":
    main()
