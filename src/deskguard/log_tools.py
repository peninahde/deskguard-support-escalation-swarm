"""The two lookups the MCP server offers an agent: search the service logs and list deploys."""


def search_logs(logs: list[dict], service: str | None = None, level: str | None = None, code: str | None = None,
                text: str | None = None, start: str | None = None, end: str | None = None, limit: int = 20) -> dict:
    raise NotImplementedError


def list_deploys(deploys: list[dict], service: str | None = None, start: str | None = None, end: str | None = None) -> list[dict]:
    raise NotImplementedError
