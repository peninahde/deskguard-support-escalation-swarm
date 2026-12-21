"""What the command line prints: the banner and the end-of-run summary. Pure text functions, so they are easy to check."""

from deskguard.runner import RunResult

BANNER = r"""
  ____            _      ____                     _
 |  _ \  ___  ___| | __ / ___|_   _  __ _ _ __ __| |
 | | | |/ _ \/ __| |/ / | |  _| | | |/ _` | '__/ _` |
 | |_| |  __/\__ \   <  | |_| | |_| | (_| | | | (_| |
 |____/ \___||___/_|\_\  \____|\__,_|\__,_|_|  \__,_|
  DeskGuard: a swarm of agents that triages support tickets and spots outages
"""

LAUNCH_COMMANDS = """\
launch commands:
  deskguard run --scenario payment_outage --task "Handle today's tickets and tell me if there is an outage"
  deskguard run --scenario payment_outage --task "..." --scenario login_outage --task "..."    (two tasks at the same time)
  deskguard interactive                                                                         (type tasks one after another)
  deskguard run --scenario payment_outage --task "..." --max-calls 8                            (test a low call limit)
  deskguard run --scenario payment_outage --task "..." --simulate-tool-failure                  (test a failing log tool)
  deskguard run --scenario payment_outage --task "..." --inject-flawed-draft                    (labelled test: the Critic must catch it)
  deskguard compare                                                                             (LangGraph vs CrewAI on 3 inputs, prints a table)
  deskguard compare --framework crewai --input payment_outage                                  (one framework, one input)
  deskguard datadog-setup                                                                       (create the Datadog dashboard and monitor from datadog/*.json)
  deskguard datadog-export                                                                      (save the live dashboard and monitor as JSON)
  uv run pytest                                                                                 (run all tests: offline, no keys needed)
  deskguard scenarios                                                                           (list the available scenarios)
exit codes: 0 completed and task check passed, 1 task check failed or run failed, 3 stopped (for example call limit reached)"""

EXIT_CODES = {"completed": 0, "failed": 1, "stopped": 3}


def exit_code(result: RunResult) -> int:
    return EXIT_CODES.get(result.status, 1)


def _result_line(result: RunResult) -> str:
    s = result.summary
    if not s.get("tickets") or (not s.get("replies") and not s.get("escalations")):
        return "No tickets were handled before the run ended"
    line = f"{s['tickets']} tickets handled: {s['replies']} customer replies, {s['escalations']} escalated to a person. "
    if s.get("incident_declared"):
        cause = f"{s['root_cause_service']} ({s['root_cause_code']})" if s.get("root_cause_service") else "cause unknown"
        deploy = f", caused by deploy {s['causal_deploy_id']}" if s.get("causal_deploy_id") else ""
        line += f"OUTAGE declared on {len(s['incident_tickets'])} tickets: {cause}{deploy}."
    else:
        line += "No outage declared."
    return line


def format_summary(result: RunResult) -> str:
    check = "PASSED" if result.passed else "FAILED"
    lines = [
        "", f"=== Run {result.run_id} finished ===",
        f"Task:        {result.task}",
        f"Scenario:    {result.scenario}",
        f"Status:      {result.status.upper()}" + ("" if result.status == "completed" else f"  ({result.reason})"),
        f"Task check:  {check}" + ("" if result.passed else "  " + "; ".join(result.check_reasons or [result.reason])),
        f"Result:      {_result_line(result)}",
    ]
    if result.summary.get("explanation"):
        lines.append(f"Why:         {result.summary['explanation']}")
    for handoff in result.handoffs:
        lines.append(f"Handoff:     {handoff['from_agent']} -> {handoff['to_agent']}: {handoff['discovered']} "
                     f"({len(handoff['info']['ticket_ids'])} tickets)")
    if result.summary.get("injected_flaw"):
        lines.append(f"Test flaw:   {result.summary['injected_flaw']['label']}; revisions needed: {result.summary['revisions']}")
    elif result.summary.get("revisions"):
        lines.append(f"Revisions:   the Critic sent drafts back {result.summary['revisions']} time(s)")
    lines += [
        f"Model calls: {result.calls_used} of {result.call_limit} allowed",
        f"Time:        {result.elapsed_seconds:.1f}s  ({result.started_at} to {result.ended_at})",
        f"Tokens:      {result.total_tokens:,} ({result.prompt_tokens:,} in, {result.completion_tokens:,} out)   Cost: ${result.cost:.4f}",
        f"Run ID:      {result.run_id}   (the same ID appears in logs, metrics and the trace)",
    ]
    if result.trace_url:
        lines.append(f"Trace:       {result.trace_url}")
    return "\n".join(lines)


def format_concurrency(results: list[RunResult]) -> str:
    """For two tasks started together: show that their time spans overlapped."""
    lines = ["", "=== Tasks that ran at the same time ==="]
    lines += [f"  {r.run_id}  {r.scenario:<18} started {r.started_at}  ended {r.ended_at}" for r in results]
    overlap = max(r.started_at for r in results) < min(r.ended_at for r in results)
    lines.append("  Their time spans overlap: yes, they ran concurrently." if overlap else "  Their time spans did not overlap.")
    return "\n".join(lines)
