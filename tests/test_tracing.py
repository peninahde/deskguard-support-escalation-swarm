"""Langfuse tracing checked offline: spans are collected in memory instead of being sent, so nothing leaves the machine."""

import asyncio
import uuid

import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from oracle_model import OracleModel

from deskguard.runner import RunConfig, run_swarm
from deskguard.tracing import LangfuseTracer, _mask

SECRET = "sk-lf-this-is-a-secret-value-123456"


@pytest.fixture
def traced_run(monkeypatch):
    """Runs the whole swarm with tracing on; returns the finished spans and the run result."""
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET)
    exporter = InMemorySpanExporter()
    # Langfuse shares one set of resources per public key, so each test uses its own key to keep its spans separate
    client = Langfuse(public_key=f"pk-lf-test-{uuid.uuid4().hex}", secret_key=SECRET, base_url="https://langfuse.invalid", tracing_enabled=True,
                      span_exporter=exporter, flush_at=1, mask=_mask)
    config = RunConfig("payment_outage", "Check today's tickets")
    result = asyncio.run(run_swarm(config, "test-key", transport=OracleModel("payment_outage"),
                                   tracer_factory=lambda run_id: LangfuseTracer(client, run_id)))
    client.shutdown()  # sends everything still waiting in the batch, so the collected spans are complete
    return exporter.get_finished_spans(), result


def attributes_text(spans):
    return " ".join(str(dict(span.attributes)) for span in spans)


def test_one_trace_holds_the_whole_run_and_is_named_by_the_run_id(traced_run):
    spans, result = traced_run

    assert len({span.context.trace_id for span in spans}) == 1
    assert result.trace_id and result.trace_id in {format(span.context.trace_id, "032x") for span in spans}
    root = next(span for span in spans if span.name == "deskguard-run")
    assert result.run_id in attributes_text([root])  # the same run_id as in the logs and the report


def test_every_agent_every_model_call_and_every_tool_call_is_a_span_in_that_trace(traced_run):
    spans, result = traced_run

    names = [span.name for span in spans]
    for agent in ("triage", "knowledge_responder", "pattern_detector", "incident_analyst", "drafter", "critic"):
        assert agent in names
    assert sum(name.endswith("-model-call") for name in names) == result.calls_used
    assert names.count("search_service_logs") == 1 and names.count("list_service_deploys") == 1


def test_the_trace_never_contains_keys_ticket_text_customer_names_or_model_answers(traced_run):
    spans, _ = traced_run

    everything = attributes_text(spans)
    for forbidden in (SECRET, "test-key", "Aisha", "Rahman", "Hello, here is the answer", "Can't remember my password"):
        assert forbidden not in everything


def test_the_trace_records_the_outcome_and_token_usage(traced_run):
    spans, result = traced_run

    root_text = attributes_text([next(span for span in spans if span.name == "deskguard-run")])
    assert "completed" in root_text and str(result.calls_used) in root_text
    assert any("usage" in key or "input" in key for span in spans if span.name.endswith("-model-call") for key in span.attributes)


def test_without_langfuse_keys_tracing_is_simply_off_and_a_run_still_works():
    from deskguard.tracing import NullTracer, make_tracer_factory

    tracer = make_tracer_factory("", "", "https://cloud.langfuse.com")("run1")
    result = asyncio.run(run_swarm(RunConfig("control_no_outage", "x"), "k", transport=OracleModel("control_no_outage"),
                                   tracer_factory=make_tracer_factory("", "", "https://cloud.langfuse.com")))

    assert isinstance(tracer, NullTracer) and result.status == "completed" and result.trace_id is None


def test_the_handoff_is_its_own_span_saying_what_was_discovered_who_received_it_and_what_information_it_got(traced_run):
    spans, _ = traced_run

    handoff = next(span for span in spans if span.name == "handoff: pattern_detector -> incident_analyst")
    text = attributes_text([handoff])
    assert "Customers see errors" in text and "T-1012" in text and "first_ticket_at" in text and "incident_analyst" in text


def test_each_agent_span_says_what_the_agent_passed_on_so_the_trace_can_be_followed_from_agent_to_agent(traced_run):
    spans, _ = traced_run

    outputs = {span.name: attributes_text([span]) for span in spans if span.name in ("triage", "pattern_detector", "incident_analyst", "critic")}
    assert "26 entries" in outputs["triage"] or "entries" in outputs["triage"]
    assert "I1" in outputs["pattern_detector"] and "checkout-service" in outputs["incident_analyst"] and "approved" in outputs["critic"]
