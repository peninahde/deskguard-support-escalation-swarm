"""Builds the real runners for `deskguard compare`: one per framework, each starting every run from a clean slate."""

from functools import partial

FRAMEWORKS = ("langgraph", "crewai")


def real_runners(frameworks: list[str], api_key: str, model: str, max_calls: int, simulate_tool_failure: bool = False,
                 tracer_factory=None) -> dict:
    options = {"max_calls": max_calls, "model": model, "simulate_tool_failure": simulate_tool_failure, "tracer_factory": tracer_factory}
    runners = {}
    for framework in frameworks:
        if framework == "langgraph":
            from deskguard.comparison.langgraph_workflow import run_outage_finder
        elif framework == "crewai":  # imported only when asked for: CrewAI is slow to load
            from deskguard.comparison.crewai_workflow import run_outage_finder
        else:
            raise ValueError(f"Unknown framework {framework!r}. Choose from: {', '.join(FRAMEWORKS)}")
        runners[framework] = partial(run_outage_finder, api_key=api_key, **options)
    return runners
