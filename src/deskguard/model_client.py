"""Calls the model API (OpenRouter, OpenAI-compatible chat completions) for the agents.

Every attempt, including each retry, goes through the budgeted HTTP layer, so it is counted against the shared limit.
Token use and cost are recorded from each response for the end-of-run summary."""

import asyncio
import json
import logging
import threading
from dataclasses import dataclass, field

import httpx

from deskguard.call_budget import BudgetExhausted, CallBudget
from deskguard.tracing import NullTracer
from deskguard.budgeted_http import DEFAULT_MAX_OUTPUT_TOKENS, DEFAULT_TIMEOUT_SECONDS, build_async_client

logger = logging.getLogger("deskguard.model")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
# Hidden reasoning tokens count against max_tokens and can leave no room for the JSON answer, so it is switched off by default.
NO_REASONING = {"enabled": False}


class ModelCallFailed(Exception):
    """The model could not be reached or kept failing after the allowed attempts."""


class UsageTracker:
    """Adds up tokens and cost over a whole run, in total and per agent. Safe to share between parallel agents."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.prompt_tokens = self.completion_tokens = 0
        self.cost = 0.0
        self.by_agent: dict[str, dict[str, float]] = {}

    def add(self, agent: str, prompt_tokens: int, completion_tokens: int, cost: float) -> None:
        with self._lock:
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.cost += cost
            part = self.by_agent.setdefault(agent, {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0, "calls": 0})
            part["prompt_tokens"] += prompt_tokens
            part["completion_tokens"] += completion_tokens
            part["cost"] += cost
            part["calls"] += 1

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ModelReply:
    text: str
    tool_calls: list[dict] = field(default_factory=list)  # [{"name": ..., "arguments": {...}}] as chosen by the model
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    finish_reason: str = ""  # "length" means the answer was cut off by the output limit


class ModelClient:
    def __init__(self, api_key: str, model: str, budget: CallBudget, usage: UsageTracker | None = None,
                 url: str = OPENROUTER_URL, max_attempts: int = 3, retry_delay_seconds: float = 1.0,
                 timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS, max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
                 reasoning: dict | None = NO_REASONING, tracer=None, **transport_options) -> None:
        self.model, self.url, self._reasoning = model, url, reasoning
        self._tracer = tracer or NullTracer()
        self.usage = usage or UsageTracker()
        self._max_attempts, self._retry_delay = max_attempts, retry_delay_seconds
        self._http = build_async_client(budget, timeout_seconds, max_output_tokens, **transport_options)
        self._headers = {"Authorization": f"Bearer {api_key}"}  # only ever sent, never logged

    async def aclose(self) -> None:
        await self._http.aclose()

    async def chat(self, agent: str, messages: list[dict], tools: list[dict] | None = None, max_tokens: int | None = None) -> ModelReply:
        body: dict = {"model": self.model, "messages": messages, "usage": {"include": True}}
        if self._reasoning is not None:
            body["reasoning"] = self._reasoning
        if max_tokens:
            body["max_tokens"] = max_tokens  # this call's own output limit; the HTTP layer still enforces the overall ceiling
        if tools:
            body["tools"] = tools
        last_problem = "unknown error"
        for attempt in range(1, self._max_attempts + 1):
            try:
                response, reply = await self._send(agent, body)
            except BudgetExhausted:
                raise  # never retried: the allowance is gone
            except httpx.TimeoutException:
                last_problem = "the request timed out"
            except httpx.TransportError as problem:
                last_problem = f"connection problem ({type(problem).__name__})"
            else:
                if reply is not None:
                    return reply
                if response.status_code not in RETRYABLE_STATUS_CODES:
                    raise ModelCallFailed(f"The model API refused the request (HTTP {response.status_code})")
                last_problem = f"HTTP {response.status_code}"
            logger.warning("model call attempt %d of %d failed: %s", attempt, self._max_attempts, last_problem,
                           extra={"agent": agent, "status": "error"})
            if attempt < self._max_attempts:
                await asyncio.sleep(self._retry_delay * attempt)
        raise ModelCallFailed(f"The model call failed after {self._max_attempts} attempts: {last_problem}")

    async def _send(self, agent: str, body: dict):
        """One attempt, traced as one model call: only token counts, cost and the finish reason are recorded, never the text."""
        with self._tracer.generation(agent, self.model) as generation:
            response = await self._http.post(self.url, json=body, headers=self._headers)
            if response.status_code != 200:
                generation.failed(f"HTTP {response.status_code}")
                return response, None
            reply = self._read_reply(agent, response.json())
            generation.done(usage_details={"input": reply.prompt_tokens, "output": reply.completion_tokens},
                            cost_details={"total": reply.cost}, metadata={"agent": agent, "finish_reason": reply.finish_reason})
            return response, reply

    def _read_reply(self, agent: str, data: dict) -> ModelReply:
        message = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        reply = ModelReply(
            text=message.get("content") or "",
            tool_calls=[{"name": call["function"]["name"], "arguments": _parse_arguments(call["function"].get("arguments"))}
                        for call in message.get("tool_calls") or []],
            prompt_tokens=usage.get("prompt_tokens", 0), completion_tokens=usage.get("completion_tokens", 0),
            cost=float(usage.get("cost") or 0.0), finish_reason=data["choices"][0].get("finish_reason") or "")
        self.usage.add(agent, reply.prompt_tokens, reply.completion_tokens, reply.cost)
        return reply


def _parse_arguments(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}
