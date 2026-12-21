"""Langfuse tracing: one trace per run, named by the run_id, with a span per agent, a generation per model call and a span per tool call.

Nothing sensitive goes into a trace: no API keys, and no prompts, ticket text or model answers. Agent spans carry a short summary of what the agent passed on (counts and ids), and each handoff is its own span.
Model calls carry only the model
name, token counts, cost and finish reason; tool calls carry the tool name and its arguments (search filters). Text is also
passed through the same secret redaction as the logs. With no Langfuse keys the NullTracer does nothing, so a run never depends on it."""

from contextlib import contextmanager

from deskguard.logging_setup import redact


def _mask(data):
    """Applied by the Langfuse client to everything it sends: strip anything that looks like a secret."""
    if isinstance(data, str):
        return redact(data)
    if isinstance(data, dict):
        return {key: _mask(value) for key, value in data.items()}
    if isinstance(data, list):
        return [_mask(item) for item in data]
    return data


class _NoHandle:
    def done(self, *args, **kwargs):
        pass

    def failed(self, *args, **kwargs):
        pass


class NullTracer:
    """Used when tracing is off. Same interface, no effect."""
    trace_id = None
    trace_url = None

    @contextmanager
    def run(self, task, scenario, max_calls, model):
        yield self

    @contextmanager
    def agent(self, name):
        yield _NoHandle()

    def handoff(self, handoff):
        pass

    @contextmanager
    def generation(self, agent, model):
        yield _NoHandle()

    @contextmanager
    def tool(self, caller, tool, arguments):
        yield _NoHandle()

    def finish(self, result):
        pass


class _Handle:
    def __init__(self, observation):
        self._observation = observation

    def done(self, **details):
        self._observation.update(**details)

    def failed(self, message: str):
        self._observation.update(level="ERROR", status_message=redact(message))


class LangfuseTracer:
    def __init__(self, client, run_id: str) -> None:
        self._client, self.run_id = client, run_id
        self.trace_id = client.create_trace_id(seed=run_id)  # derived from the run_id, so the trace can always be found from it
        self._root = None

    @property
    def trace_url(self):
        try:
            return self._client.get_trace_url(trace_id=self.trace_id)
        except Exception:  # looking up the link needs the network; a run must never fail because of tracing
            return None

    @contextmanager
    def run(self, task, scenario, max_calls, model):
        from langfuse import propagate_attributes
        with propagate_attributes(trace_name="deskguard-run", session_id=self.run_id, tags=["deskguard", scenario],
                                  metadata={"run_id": self.run_id, "scenario": scenario, "model": model}):
            with self._client.start_as_current_observation(
                    trace_context={"trace_id": self.trace_id}, name="deskguard-run", as_type="span",
                    input={"task": task, "scenario": scenario, "max_calls": max_calls}) as root:
                self._root = root
                yield self

    @contextmanager
    def agent(self, name):
        with self._client.start_as_current_observation(name=name, as_type="agent") as observation:
            yield _Handle(observation)

    def handoff(self, handoff):
        """One span per handoff: what was discovered, who receives the work, and the information it receives."""
        name = f"handoff: {handoff['from_agent']} -> {handoff['to_agent']}"
        with self._client.start_as_current_observation(name=name, as_type="span", input={"discovered": handoff["discovered"]},
                                                       output={"to_agent": handoff["to_agent"], "info": handoff["info"]}):
            pass

    @contextmanager
    def generation(self, agent, model):
        with self._client.start_as_current_observation(name=f"{agent}-model-call", as_type="generation", model=model,
                                                       metadata={"agent": agent}) as observation:
            try:
                yield _Handle(observation)
            except BaseException as problem:
                observation.update(level="ERROR", status_message=redact(f"{type(problem).__name__}: {problem}")[:200])
                raise

    @contextmanager
    def tool(self, caller, tool, arguments):
        with self._client.start_as_current_observation(name=tool, as_type="tool", input=arguments, metadata={"caller": caller}) as observation:
            try:
                yield _Handle(observation)
            except BaseException as problem:
                observation.update(level="ERROR", status_message=redact(f"{type(problem).__name__}: {problem}")[:200])
                raise

    def finish(self, result):
        """Record the outcome on the trace (called before the run span closes) and send everything."""
        self._root.update(output={"status": result.status, "task_check_passed": result.passed, "model_calls": result.calls_used,
                                  "call_limit": result.call_limit, "tokens": result.total_tokens, "cost": result.cost,
                                  "reason": redact(result.reason)[:300]},
                          metadata={"run_id": self.run_id})
        try:
            self._client.flush()
        except Exception:
            pass  # tracing is best effort


def make_tracer_factory(public_key: str, secret_key: str, base_url: str):
    """Returns a function run_id -> tracer. Without both keys, tracing is simply off."""
    if not (public_key and secret_key):
        return lambda run_id: NullTracer()
    from langfuse import Langfuse
    client = Langfuse(public_key=public_key, secret_key=secret_key, base_url=base_url, mask=_mask)
    return lambda run_id: LangfuseTracer(client, run_id)
