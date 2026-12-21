"""The revision can be shown afterwards: what the Critic asked for, what the Drafter changed, and it is printed in the summary."""

import asyncio

from oracle_model import OracleModel

from deskguard.report import format_summary
from deskguard.runner import RunConfig, run_swarm


def flawed_run():
    return asyncio.run(run_swarm(RunConfig("payment_outage", "x", inject_flawed_draft=True), "k", transport=OracleModel("payment_outage")))


def test_a_deliberately_flawed_draft_leaves_a_trail_with_the_feedback_the_flawed_text_and_the_fixed_text():
    result = flawed_run()

    trail = result.summary["revision_trail"]
    flawed_ticket = result.summary["injected_flaw"]["ticket_id"]
    step = next(item for item in trail if item["ticket_id"] == flawed_ticket)
    assert "full refund" in step["before"] and "full refund" not in step["after"] and step["feedback"] and step["round"] == 2


def test_the_summary_shows_the_critics_feedback_and_what_the_drafter_removed_from_the_draft():
    shown = format_summary(flawed_run())

    assert "Feedback:    Critic to Drafter on" in shown and "Changed:" in shown and "Removed: We will give you a full refund" in shown


def test_a_run_without_revisions_has_no_trail_and_prints_no_feedback_lines():
    result = asyncio.run(run_swarm(RunConfig("control_no_outage", "x"), "k", transport=OracleModel("control_no_outage")))

    assert result.summary["revision_trail"] == [] and "Feedback:" not in format_summary(result)
