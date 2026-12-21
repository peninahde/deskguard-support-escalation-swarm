"""Both comparison workflows are traced like the full app: one trace per run, agent spans, the handoff, model calls and MCP tool calls.
Spans are collected in memory (nothing is sent), against the perfect fake model."""

import asyncio
import uuid

import pytest
from fake_openai_server import FakeOpenAIServer
from langfuse import Langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from oracle_model import OracleModel

from deskguard.comparison import crewai_workflow, langgraph_workflow
from deskguard.tracing import LangfuseTracer, _mask

SECRET = "sk-lf-comparison-secret-value-123456"


def traced(framework, monkeypatch):
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET)
    exporter = InMemorySpanExporter()
    client = Langfuse(public_key=f"pk-lf-test-{uuid.uuid4().hex}", secret_key=SECRET, base_url="https://langfuse.invalid",
                      span_exporter=exporter, flush_at=1, mask=_mask)
    factory = lambda run_id: LangfuseTracer(client, run_id)
    if framework == "langgraph":
        row = asyncio.run(langgraph_workflow.run_outage_finder("payment_outage", "k", transport=OracleModel("payment_outage"), tracer_factory=factory))
    else:
        server = FakeOpenAIServer("payment_outage")
        try:
            row = asyncio.run(crewai_workflow.run_outage_finder("payment_outage", "k", base_url=server.base_url, tracer_factory=factory))
        finally:
            server.close()
    client.shutdown()
    return exporter.get_finished_spans(), row


@pytest.mark.parametrize("framework, agents, handoff", [
    ("langgraph", ("pattern_detector", "incident_analyst"), "handoff: pattern_detector -> incident_analyst"),
    ("crewai", ("finder", "investigator"), "handoff: finder -> investigator")])
def test_one_trace_per_run_with_both_agents_the_handoff_every_model_call_and_every_tool_call(framework, agents, handoff, monkeypatch):
    spans, row = traced(framework, monkeypatch)

    names = [span.name for span in spans]
    assert len({span.context.trace_id for span in spans}) == 1 and row.run_id
    assert row.run_id in str(dict(next(span for span in spans if span.name == "deskguard-run").attributes))
    for agent in agents:
        assert agent in names
    assert handoff in names
    assert sum(name.endswith("-model-call") for name in names) == row.model_calls
    assert names.count("search_service_logs") + names.count("list_service_deploys") == len(row.tool_calls) > 0


@pytest.mark.parametrize("framework", ["langgraph", "crewai"])
def test_the_comparison_traces_never_contain_keys_or_ticket_text(framework, monkeypatch):
    spans, _ = traced(framework, monkeypatch)

    everything = " ".join(str(dict(span.attributes)) for span in spans)
    for forbidden in (SECRET, "Aisha", "Rahman", "Can't remember my password"):
        assert forbidden not in everything
