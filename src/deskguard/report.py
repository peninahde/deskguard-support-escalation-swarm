"""What the command line prints: the banner and the end-of-run summary. Pure text functions, so they are easy to check."""

import datetime
import re
import textwrap

from deskguard.runner import RunResult
from deskguard.style import paint, terminal_width, wrap_field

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


TEAM = (
    ("triage", "sorts every ticket by topic and urgency and flags the ones a person must handle"),
    ("knowledge_responder", "looks for an answer in the help-centre articles (works at the same time as the next agent)"),
    ("pattern_detector", "spots bursts of similar tickets and decides whether they are an outage"),
    ("incident_analyst", "searches the service logs through the MCP tool to find the cause"),
    ("drafter", "writes the customer replies and the notes for people"),
    ("critic", "checks every draft against the reply policy and sends weak ones back"),
)
SCENARIO_NOTES = {
    "payment_outage": "customers cannot pay (a day with a real outage)",
    "login_outage": "customers cannot sign in (a day with a real outage)",
    "invoice_outage": "invoices will not download (a day with a real outage)",
    "control_no_outage": "an ordinary day with no outage, so no alarm should be raised",
}
LOGO_COLORS = ("cyan", "cyan", "bright_cyan", "bright_blue", "bright_blue")


def banner(color: bool = False) -> str:
    """The logo, with a soft blue gradient on a terminal."""
    art = BANNER.strip("\n").splitlines()
    shown = [paint(line, LOGO_COLORS[min(number, len(LOGO_COLORS) - 1)], "bold", enabled=color) for number, line in enumerate(art[:5])]
    shown += [paint(line, "dim", enabled=color) for line in art[5:]]
    return "\n" + "\n".join(shown) + "\n"


def team_roster(color: bool = False) -> str:
    lines = [paint("Your team", "bold", enabled=color)]
    lines += [f"  {paint(name.ljust(20), 'cyan', enabled=color)}{role}" for name, role in TEAM]
    return "\n".join(lines)


def greeting(now: datetime.datetime | None = None) -> str:
    hour = (now or datetime.datetime.now()).hour
    return "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"


def welcome(scenarios: list[str], color: bool = False, now: datetime.datetime | None = None) -> str:
    """The opening page: a greeting, what the team does, who is on it, what there is to try."""
    lines = [banner(color), paint(f"{greeting(now)}, and welcome to DeskGuard.", "bold", enabled=color),
             "Six agents work through a day of support tickets together: they answer what they can, notice when something is broken for",
             "many customers at once, track down the cause in the logs, and write careful replies that a second agent double-checks.", "",
             team_roster(color), "", paint("Today's scenarios", "bold", enabled=color)]
    lines += [f"  {paint(name.ljust(20), 'green', enabled=color)}{SCENARIO_NOTES.get(name, '')}" for name in scenarios]
    lines += ["", paint("Good ways to start", "bold", enabled=color),
              f"  {paint('deskguard interactive', 'cyan', enabled=color)}   pick a scenario and type your own task",
              f"  {paint('deskguard run --scenario payment_outage --task \"...\"', 'cyan', enabled=color)}",
              f"  {paint('deskguard compare', 'cyan', enabled=color)}       LangGraph and CrewAI side by side",
              f"  {paint('deskguard --help', 'cyan', enabled=color)}        every command and option", ""]
    return "\n".join(lines)


def starting_line(scenario: str, task: str, max_calls: int, color: bool = False) -> str:
    return (f"{paint('>', 'cyan', 'bold', enabled=color)} {paint(scenario.ljust(18), 'bold', enabled=color)}"
            f"{paint('task:', 'dim', enabled=color)} {task}   {paint(f'(call limit {max_calls})', 'dim', enabled=color)}")


RUN_COLORS = ("cyan", "magenta", "yellow", "blue")
_run_colors: dict[str, str] = {}


def progress_line(run_id: str, agent: str, seconds: float, color: bool = False) -> str:
    """One finished agent. Each run keeps its own colour, so two tasks running at once can be told apart."""
    own = _run_colors.setdefault(run_id, RUN_COLORS[len(_run_colors) % len(RUN_COLORS)])
    return (f"  {paint('✓', 'green', enabled=color)} {(agent + ' finished').ljust(30)}{paint(f'{seconds:>6.1f}s', 'dim', enabled=color)}   "
            f"{paint(run_id, own, enabled=color)}")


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


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def _what_changed(before: str, after: str) -> tuple[list[str], list[str]]:
    """The sentences that were taken out and the ones that were put in, so a revision can be explained in a few words."""
    old, new = _sentences(before), _sentences(after)
    return [sentence for sentence in old if sentence not in new], [sentence for sentence in new if sentence not in old]


STATUS_COLORS = {"completed": "bright_green", "failed": "bright_red", "stopped": "bright_yellow"}


def format_summary(result: RunResult, color: bool = False, width: int | None = None) -> str:
    """The end-of-run report, in sections separated by blank lines: the task, the outcome, the teamwork, the usage, the tracking."""
    width = width or terminal_width()
    status_color = STATUS_COLORS.get(result.status, "bright_red")
    checked = "PASSED" if result.passed else "FAILED"
    # when the reason is exactly what the Task check line says next, it is not printed twice
    repeats_the_check = result.status == "completed" or (bool(result.check_reasons) and result.reason == "; ".join(result.check_reasons))

    def field(label, value, styles=()):
        lines = wrap_field(label, value, width)
        if styles:  # colour the value only, so the columns stay aligned
            lines[0] = lines[0][:13] + paint(lines[0][13:], *styles, enabled=color)
            lines[1:] = [" " * 13 + paint(line[13:], *styles, enabled=color) for line in lines[1:]]
        return [paint(lines[0][:13], "dim", enabled=color) + lines[0][13:]] + lines[1:]

    sections = [
        [paint(f"=== Run {result.run_id} finished ===", status_color, "bold", enabled=color)],
        field("Task:", result.task) + field("Scenario:", result.scenario),
        field("Status:", result.status.upper() + ("" if repeats_the_check else f"  ({result.reason})"), (status_color, "bold"))
        + field("Task check:", checked + ("" if result.passed else "  " + "; ".join(result.check_reasons or [result.reason])),
                ("bright_green" if result.passed else "bright_red", "bold"))
        + field("Result:", _result_line(result)),
    ]
    groups = []
    if result.summary.get("explanation"):
        groups.append(field("Why:", result.summary["explanation"]))
    for handoff in result.handoffs:
        found = textwrap.shorten(handoff["discovered"], width=160, placeholder="…")  # the full text stays in the run record
        groups.append(field("Handoff:", f"{handoff['from_agent']} -> {handoff['to_agent']}: {found} ({len(handoff['info']['ticket_ids'])} tickets)"))
    if result.summary.get("injected_flaw"):
        groups.append(field("Test flaw:", f"{result.summary['injected_flaw']['label']}; revisions needed: {result.summary['revisions']}"))
    elif result.summary.get("revisions"):
        groups.append(field("Revisions:", f"the Critic sent drafts back {result.summary['revisions']} time(s)"))
    for step in result.summary.get("revision_trail", [])[:2]:  # the first two are enough to read; the rest are in the run record
        removed, added = _what_changed(step["before"], step["after"])
        groups.append(field("Feedback:", f"Critic to Drafter on {step['ticket_id']}: {textwrap.shorten(step['feedback'], width=220, placeholder='…')}")
                      + field("Changed:", f"{step['ticket_id']} was rewritten. Removed: {textwrap.shorten(' '.join(removed) or '(nothing)', width=160, placeholder='…')}"
                                          f"  Added: {textwrap.shorten(' '.join(added) or '(nothing)', width=160, placeholder='…')}"))
    if len(result.summary.get("revision_trail", [])) > 2:
        groups.append(field("", f"and {len(result.summary['revision_trail']) - 2} more rewritten draft(s), see the run record"))
    if groups:  # one blank line between the findings, so each label is easy to find
        sections.append(["\n\n".join("\n".join(group) for group in groups)])
    sections.append(field("Model calls:", f"{result.calls_used} of {result.call_limit} allowed")
                    + field("Time:", f"{result.elapsed_seconds:.1f}s  ({result.started_at} to {result.ended_at})")
                    + field("Tokens:", f"{result.total_tokens:,} ({result.prompt_tokens:,} in, {result.completion_tokens:,} out)   Cost: ${result.cost:.4f}"))
    tracking = field("Run ID:", f"{result.run_id}   (the same ID appears in logs, metrics and the trace)")
    if result.trace_url:
        tracking += field("Trace:", result.trace_url)
    sections.append(tracking)
    return "\n" + "\n\n".join("\n".join(section) for section in sections)


def format_concurrency(results: list[RunResult], color: bool = False) -> str:
    """For two tasks started together: show that their time spans overlapped."""
    lines = ["", paint("=== Tasks that ran at the same time ===", "bold", enabled=color)]
    lines += [f"  {r.run_id}  {r.scenario:<18} started {r.started_at}  ended {r.ended_at}" for r in results]
    overlap = max(r.started_at for r in results) < min(r.ended_at for r in results)
    lines.append("  " + (paint("Their time spans overlap: yes, they ran concurrently.", "bright_green", enabled=color) if overlap
                         else "Their time spans did not overlap."))
    return "\n".join(lines)
