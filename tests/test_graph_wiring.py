"""The swarm's wiring, run with fake agents (no model, no network): who runs when, in parallel or not, and the revision loop."""

import asyncio

import pytest

from deskguard.graph import AGENT_NAMES, build_graph


def fake_agents(calls, clusters=None, verdicts=None, delay=0.0):
    """Fake agents that record what they saw. `verdicts` is the critic's successive answers."""
    verdicts = list(verdicts or [{"approved": True, "feedback": ""}])

    async def triage(state):
        calls.append("triage")
        return {"triage": {"T-1": "reply"}}

    async def knowledge_responder(state):
        calls.append("knowledge_responder")
        await asyncio.sleep(delay)
        return {"kb_notes": {"T-1": "kb-001"}}

    async def pattern_detector(state):
        calls.append("pattern_detector")
        await asyncio.sleep(delay)
        return {"confirmed_clusters": clusters or []}

    async def incident_analyst(state):
        calls.append("incident_analyst")
        return {"incident": {"cause": "checkout-service"},
                "handoffs": [{"from_agent": "pattern_detector", "to_agent": "incident_analyst",
                              "discovered": "cluster of payment tickets", "info": "cluster T-1..T-3"}]}

    async def drafter(state):
        calls.append(f"drafter(saw kb={'kb_notes' in state}, incident={state.get('incident') is not None})")
        return {"drafts": {"T-1": "reply text"}, "revision_count": state.get("revision_count", 0) + 1}

    async def critic(state):
        calls.append("critic")
        return {"critic_verdict": verdicts.pop(0) if len(verdicts) > 1 else verdicts[0]}

    return dict(zip(AGENT_NAMES, [triage, knowledge_responder, pattern_detector, incident_analyst, drafter, critic]))


def run(agents, **state):
    return asyncio.run(build_graph(agents).ainvoke({"max_revisions": 2, **state}))


def test_with_no_cluster_the_incident_analyst_is_skipped_and_the_drafter_runs_once_after_both_branches_finished():
    calls = []

    result = run(fake_agents(calls))

    assert "incident_analyst" not in calls and not result.get("handoffs")
    drafter_call = "drafter(saw kb=True, incident=False)"
    assert calls[0] == "triage" and calls[-2:] == [drafter_call, "critic"]
    assert calls.index("knowledge_responder") < calls.index(drafter_call) and calls.index("pattern_detector") < calls.index(drafter_call)
    assert sum(call.startswith("drafter") for call in calls) == 1


def test_a_confirmed_cluster_hands_off_to_the_incident_analyst_before_the_drafter_and_the_handoff_is_recorded():
    calls = []

    result = run(fake_agents(calls, clusters=[{"ticket_ids": ["T-1", "T-2", "T-3"]}]))

    assert calls.index("pattern_detector") < calls.index("incident_analyst") < calls.index("drafter(saw kb=True, incident=True)")
    assert result["handoffs"][0]["to_agent"] == "incident_analyst" and result["incident"]["cause"] == "checkout-service"


def test_the_knowledge_responder_and_the_pattern_detector_run_at_the_same_time():
    result = run(fake_agents([], delay=0.2))

    spans = {entry["agent"]: (entry["start"], entry["end"]) for entry in result["timeline"]}
    knowledge, pattern = spans["knowledge_responder"], spans["pattern_detector"]
    assert knowledge[0] < pattern[1] and pattern[0] < knowledge[1]  # the two time spans overlap


def test_a_rejected_draft_goes_back_to_the_drafter_until_the_critic_approves():
    calls = []

    run(fake_agents(calls, verdicts=[{"approved": False, "feedback": "promises a refund"}, {"approved": True, "feedback": ""}]))

    assert sum(call.startswith("drafter") for call in calls) == 2 and sum(call == "critic" for call in calls) == 2


def test_a_critic_that_never_approves_cannot_loop_forever_because_revisions_are_limited():
    calls = []

    result = run(fake_agents(calls, verdicts=[{"approved": False, "feedback": "still wrong"}]), max_revisions=1)

    assert sum(call.startswith("drafter") for call in calls) == 2  # the first draft plus one revision
    assert result["critic_verdict"]["approved"] is False


def test_building_the_graph_without_one_of_the_agents_is_rejected_by_name():
    agents = fake_agents([])
    del agents["critic"]

    with pytest.raises(ValueError, match="critic"):
        build_graph(agents)
