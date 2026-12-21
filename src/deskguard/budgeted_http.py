"""An HTTP layer that makes every model request pass through the shared CallBudget.

Counting here, at the lowest level, means nothing can slip past the limit: agent calls, tool-selection calls, retries and
concurrent calls are all just requests. The call is reserved BEFORE it is sent, and every request also gets an output cap."""

import json

import httpx

from deskguard.call_budget import CallBudget

DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_OUTPUT_TOKENS = 2000  # the ceiling for any single call; each agent asks for what it needs below it


def cap_output_tokens(request: httpx.Request, max_output_tokens: int) -> httpx.Request:
    """Return the request with max_tokens set to at most the cap (added if missing). Non-JSON bodies are left alone."""
    try:
        body = json.loads(request.content)
    except (ValueError, httpx.RequestNotRead):
        return request
    if not isinstance(body, dict):
        return request
    body["max_tokens"] = min(int(body.get("max_tokens") or max_output_tokens), max_output_tokens)
    headers = {name: value for name, value in request.headers.items() if name.lower() != "content-length"}
    return httpx.Request(request.method, request.url, headers=headers, content=json.dumps(body).encode("utf-8"),
                         extensions=request.extensions)


class BudgetedTransport(httpx.AsyncBaseTransport, httpx.BaseTransport):
    def __init__(self, budget: CallBudget, max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
                 inner_async: httpx.AsyncBaseTransport | None = None, inner_sync: httpx.BaseTransport | None = None) -> None:
        self._budget = budget
        self._max_output_tokens = max_output_tokens
        self._inner_async = inner_async or httpx.AsyncHTTPTransport()
        self._inner_sync = inner_sync or httpx.HTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        self._budget.reserve()  # raises BudgetExhausted; nothing is sent when the limit is reached
        return await self._inner_async.handle_async_request(cap_output_tokens(request, self._max_output_tokens))

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self._budget.reserve()
        return self._inner_sync.handle_request(cap_output_tokens(request, self._max_output_tokens))


def build_async_client(budget: CallBudget, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
                       max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS, **transport_options) -> httpx.AsyncClient:
    """An async HTTP client for the model API: every request is budgeted, capped in output size and time-limited."""
    transport = BudgetedTransport(budget, max_output_tokens, **transport_options)
    return httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(timeout_seconds))
