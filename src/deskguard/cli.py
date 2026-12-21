"""The DeskGuard command line."""

import argparse
import asyncio
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

from deskguard.comparison.common import INPUTS
from deskguard.comparison.launch import FRAMEWORKS, real_runners
from deskguard.comparison.table import format_markdown, format_table, run_comparison
from deskguard.datadog_logs import DatadogLogHandler
from deskguard.datadog_metrics import DatadogMetrics
from deskguard.datadog_setup import DatadogSetup, DatadogSetupError
from deskguard.logging_setup import configure_logging
from deskguard.report import (BANNER, LAUNCH_COMMANDS, banner, exit_code, format_concurrency, format_summary, progress_line,
                              starting_line, team_roster, welcome)
from deskguard.runner import ROOT, RunConfig, run_swarm, write_run_record
from deskguard.settings import DEFAULT_MAX_CALLS, Settings
from deskguard.style import color_enabled, paint
from deskguard.tracing import make_tracer_factory

DEFAULT_TASK = "Handle today's support tickets and tell me if there is an outage"


def list_scenarios() -> list[str]:
    return sorted(path.name for path in (ROOT / "data" / "scenarios").iterdir() if (path / "tickets.json").is_file())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deskguard", description=BANNER + "\nGive DeskGuard a task and a set of tickets; six agents handle them together.",
        epilog=LAUNCH_COMMANDS, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command")  # with no command, the welcome page is shown
    run = commands.add_parser("run", help="run one task, or two at the same time", description=BANNER, epilog=LAUNCH_COMMANDS,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
    run.add_argument("--scenario", action="append", help="scenario to handle (repeat it, with a matching --task, to run two at once)")
    run.add_argument("--task", action="append", help="what you want done, in your own words")
    run.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS, help=f"limit on model calls for each run (default {DEFAULT_MAX_CALLS})")
    run.add_argument("--simulate-tool-failure", action="store_true", help="make the log tool fail, to test failure handling")
    run.add_argument("--inject-flawed-draft", action="store_true", help="labelled test: one first draft is made flawed on purpose")
    run.add_argument("--no-trace", action="store_true", help="do not send a Langfuse trace for this run")
    run.add_argument("--no-datadog", action="store_true", help="do not send logs to Datadog")
    run.add_argument("--model", help="override the model (default from DESKGUARD_MODEL or the built-in default)")
    interactive = commands.add_parser("interactive", help="type tasks one after another", description=BANNER, epilog=LAUNCH_COMMANDS,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    interactive.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS)
    compare = commands.add_parser("compare", help="run the small outage finder in LangGraph and CrewAI and print a results table",
                                  description=BANNER, epilog=LAUNCH_COMMANDS, formatter_class=argparse.RawDescriptionHelpFormatter)
    compare.add_argument("--framework", choices=[*FRAMEWORKS, "both"], default="both", help="which framework to run (default both)")
    compare.add_argument("--input", action="append", help=f"scenario to run (repeat for several; default: {', '.join(INPUTS)})")
    compare.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS, help=f"limit on model calls for each run (default {DEFAULT_MAX_CALLS})")
    compare.add_argument("--simulate-tool-failure", action="store_true", help="make the log tool fail, to test failure handling")
    compare.add_argument("--output", default="comparison/results.md",
                         help="where to save the table as markdown (default comparison/results.md); the outputs and checks go beside it as .json")
    compare.add_argument("--no-trace", action="store_true", help="do not send Langfuse traces for these runs")
    compare.add_argument("--model", help="override the model (default from DESKGUARD_MODEL or the built-in default)")
    commands.add_parser("scenarios", help="list the available scenarios")
    commands.add_parser("datadog-setup", help="create or update the Datadog dashboard and monitor from datadog/*.json")
    commands.add_parser("datadog-export", help="save the live dashboard and monitor as JSON in datadog/exported/")
    return parser


def _configs(arguments, scenarios: list[str]) -> list[RunConfig]:
    chosen = arguments.scenario or []
    tasks = arguments.task or []
    if not chosen:
        raise SystemExit("Please give --scenario (one of: " + ", ".join(scenarios) + ")")
    if len(tasks) not in (0, 1, len(chosen)) or len(chosen) > 2:
        raise SystemExit("Give one --task per --scenario, and at most two runs at a time")
    unknown = [name for name in chosen if name not in scenarios]
    if unknown:
        raise SystemExit(f"Unknown scenario {unknown[0]!r}. Choose from: {', '.join(scenarios)}")
    tasks = (tasks * len(chosen)) if len(tasks) <= 1 else tasks
    tasks = tasks or [DEFAULT_TASK] * len(chosen)
    return [RunConfig(scenario=name, task=task, max_calls=arguments.max_calls, simulate_tool_failure=arguments.simulate_tool_failure,
                      inject_flawed_draft=arguments.inject_flawed_draft) for name, task in zip(chosen, tasks)]


def _show_progress(run_id: str, agent: str, seconds: float) -> None:
    print(progress_line(run_id, agent, seconds, color_enabled()), flush=True)


async def _run_all(configs, settings: Settings, transport_for, tracer_factory=None, metrics=None):
    for config in configs:
        config.model = settings.model
    color = color_enabled()
    print(banner(color))
    print(team_roster(color) + "\n")
    jobs = []
    for config in configs:
        transport = transport_for(config.scenario) if transport_for else None
        print(starting_line(config.scenario, config.task, config.max_calls, color), flush=True)
        jobs.append(run_swarm(config, settings.openrouter_api_key, transport=transport, progress=_show_progress,
                              tracer_factory=tracer_factory, metrics=metrics))
    results = await asyncio.gather(*jobs)
    for result in results:
        write_run_record(result)
        print(format_summary(result, color))
    if len(results) > 1:
        print(format_concurrency(results, color))
    return results


def main(argv: list[str] | None = None, *, transport_for=None, input_function=input, comparison_runners=None) -> int:
    arguments = build_parser().parse_args(argv)
    scenarios = list_scenarios()
    if arguments.command is None:
        print(welcome(scenarios, color_enabled()))
        return 0
    if arguments.command == "scenarios":
        print("\n".join(scenarios))
        return 0
    settings = Settings.load()
    if arguments.command in ("datadog-setup", "datadog-export"):
        return _datadog_setup(arguments.command, settings)
    if getattr(arguments, "model", None):
        settings = Settings(**{**settings.__dict__, "model": arguments.model})
    if not settings.openrouter_api_key and not transport_for and not comparison_runners:
        print("OPENROUTER_API_KEY is not set. Put it in the .env file (see .env.example) or the environment.", file=sys.stderr)
        return 2
    configure_logging(log_dir=Path("logs"), console_level="ERROR")  # the file gets everything; the screen stays readable
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per model request is noise
    datadog = _datadog_handler(settings, arguments, transport_for or comparison_runners)
    try:
        if arguments.command == "compare":
            return _compare(arguments, scenarios, settings, comparison_runners)
        return _dispatch(arguments, scenarios, settings, transport_for, input_function)
    finally:
        if datadog:
            datadog.close()  # sends the last logs before the program ends


def _compare(arguments, scenarios: list[str], settings: Settings, runners_for=None) -> int:
    inputs = arguments.input or list(INPUTS)
    unknown = [name for name in inputs if name not in scenarios]
    if unknown:
        raise SystemExit(f"Unknown input {unknown[0]!r}. Choose from: {', '.join(scenarios)}")
    frameworks = list(FRAMEWORKS) if arguments.framework == "both" else [arguments.framework]
    make = runners_for or real_runners
    runners = make(frameworks, api_key=settings.openrouter_api_key, model=settings.model, max_calls=arguments.max_calls,
                   simulate_tool_failure=arguments.simulate_tool_failure,
                   tracer_factory=None if runners_for or arguments.no_trace else _tracer_factory(settings, arguments, None))

    color = color_enabled()

    def announced(framework, run):
        async def run_and_say(scenario):
            print(f"  {paint('...', 'dim', enabled=color)} {framework.ljust(10)}{scenario}", flush=True)
            row = await run(scenario)
            mark = paint("✓", "bright_green", enabled=color) if row.success else paint("✗", "bright_red", enabled=color)
            outcome = "success" if row.success else f"no success ({row.status})"
            print(f"  {mark} {framework.ljust(10)}{scenario.ljust(18)}{outcome.ljust(22)}{row.model_calls:>3} calls {row.seconds:>6.1f}s   "
                  f"{paint('run ' + row.run_id, 'dim', enabled=color)}", flush=True)
            if row.trace_url:
                print(paint(f"      trace: {row.trace_url}", "dim", enabled=color), flush=True)
            return row
        return run_and_say

    print(banner(color))
    print(f"Comparing {' and '.join(frameworks)} on {len(inputs)} input(s), one run at a time, each with its own {arguments.max_calls}-call allowance.\n")
    rows = asyncio.run(run_comparison(inputs, {name: announced(name, run) for name, run in runners.items()}))
    print("\n" + format_table(rows, color))
    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(format_markdown(rows) + "\n", encoding="utf-8")
    details = output.with_suffix(".json")
    details.write_text(json.dumps([asdict(row) for row in rows], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved the table to {output} and every run's output and check to {details}")
    return 0 if all(row.success for row in rows) else 1


def _datadog_setup(command: str, settings: Settings, transport=None) -> int:
    if not (settings.datadog_api_key and settings.datadog_app_key):
        print("DD_API_KEY and DD_APP_KEY must both be set (see .env.example).", file=sys.stderr)
        return 2
    setup = DatadogSetup(settings.datadog_api_key, settings.datadog_app_key, settings.datadog_site, transport=transport)
    try:
        if command == "datadog-setup":
            for label, apply in (("Dashboard", setup.apply_dashboard), ("Monitor", setup.apply_monitor)):
                action, link = apply()
                print(f"{label} {action}: {link}")
        else:
            for path in setup.export():
                print(f"Exported {path}")
        return 0
    except DatadogSetupError as problem:
        print(f"Datadog: {problem}", file=sys.stderr)
        return 1
    finally:
        setup.close()


def _metrics(settings: Settings, arguments, transport_for):
    """Metrics go to Datadog when its key is set (never in offline test runs that inject a fake model)."""
    if transport_for or getattr(arguments, "no_datadog", False) or not settings.datadog_api_key:
        return None
    return DatadogMetrics(settings.datadog_api_key, settings.datadog_site)


def _datadog_handler(settings: Settings, arguments, transport_for):
    """Logs go to Datadog when its key is set (never in offline test runs that inject a fake model)."""
    if transport_for or getattr(arguments, "no_datadog", False) or not settings.datadog_api_key:
        return None
    handler = DatadogLogHandler(settings.datadog_api_key, settings.datadog_site)
    logging.getLogger().addHandler(handler)
    return handler


def _dispatch(arguments, scenarios, settings, transport_for, input_function) -> int:
    if arguments.command == "run":
        results = asyncio.run(_run_all(_configs(arguments, scenarios), settings, transport_for, _tracer_factory(settings, arguments, transport_for),
                                           _metrics(settings, arguments, transport_for)))
        return max(exit_code(result) for result in results)
    return _interactive(arguments, scenarios, settings, transport_for, input_function)


def _tracer_factory(settings: Settings, arguments, transport_for):
    """Langfuse tracing is on when both keys are set (and never in offline test runs, which inject a fake model)."""
    if transport_for or getattr(arguments, "no_trace", False):
        return None
    return make_tracer_factory(settings.langfuse_public_key, settings.langfuse_secret_key, settings.langfuse_base_url)


def _interactive(arguments, scenarios, settings, transport_for, input_function) -> int:
    color = color_enabled()
    print(welcome(scenarios, color))
    print("Available scenarios: " + ", ".join(scenarios))
    print(paint("Type a scenario name, then a task. Press Enter on an empty scenario or type 'quit' to leave.", "dim", enabled=color))
    code = 0
    while True:
        scenario = input_function("\n" + paint("Scenario> ", "bold", "cyan", enabled=color)).strip()
        if scenario in ("", "quit", "exit"):
            return code
        if scenario not in scenarios:
            print(paint(f"Unknown scenario {scenario!r}. Choose from: {', '.join(scenarios)}", "yellow", enabled=color))
            continue
        task = input_function(paint("Task> ", "bold", "cyan", enabled=color)).strip() or DEFAULT_TASK
        results = asyncio.run(_run_all([RunConfig(scenario, task, max_calls=arguments.max_calls)], settings, transport_for,
                                       _tracer_factory(settings, arguments, transport_for), _metrics(settings, arguments, transport_for)))
        code = max(code, exit_code(results[0]))


def cli() -> None:
    sys.exit(main())
