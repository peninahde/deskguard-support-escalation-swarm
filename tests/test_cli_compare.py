"""`deskguard compare` run in-process with fake runners: what it prints, saves, selects and returns."""

import pytest

from deskguard.cli import main
from deskguard.comparison.common import INPUTS, ComparisonRow


@pytest.fixture(autouse=True)
def isolated_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)


def make_runners(succeed=True, seen=None):
    def runners(frameworks, **options):
        if seen is not None:
            seen.append((list(frameworks), options))

        def runner(framework):
            async def run(scenario):
                return ComparisonRow(framework=framework, scenario=scenario, success=succeed, status="completed" if succeed else "failed",
                                     reason="", model_calls=5, call_limit=options["max_calls"], seconds=1.5, prompt_tokens=900, completion_tokens=100, cost=0.001)
            return run
        return {name: runner(name) for name in frameworks}
    return runners


def test_by_default_both_frameworks_run_on_all_three_inputs_and_the_table_is_printed_and_saved(capsys, tmp_path):
    code = main(["compare"], comparison_runners=make_runners())

    shown = capsys.readouterr().out
    assert code == 0 and "DeskGuard" in shown
    for scenario in INPUTS:
        assert shown.count(scenario) >= 2
    assert "langgraph" in shown and "crewai" in shown and "1,000" in shown
    saved = (tmp_path / "comparison" / "results.md").read_text(encoding="utf-8")
    assert saved.startswith("| Input") and len(saved.splitlines()) == 2 + 6
    import json
    details = json.loads((tmp_path / "comparison" / "results.json").read_text(encoding="utf-8"))
    assert len(details) == 6 and {"finding", "check", "tool_calls", "handoff", "run_id"} <= set(details[0])


def test_one_framework_and_one_input_can_be_chosen_and_the_options_reach_the_runners():
    seen = []

    main(["compare", "--framework", "crewai", "--input", "login_outage", "--max-calls", "7", "--simulate-tool-failure"],
         comparison_runners=make_runners(seen=seen))

    frameworks, options = seen[0]
    assert frameworks == ["crewai"] and options["max_calls"] == 7 and options["simulate_tool_failure"] is True


def test_the_exit_code_is_one_when_any_row_is_not_a_success():
    assert main(["compare", "--input", "payment_outage"], comparison_runners=make_runners(succeed=False)) == 1


def test_an_unknown_input_is_refused_with_the_valid_choices():
    with pytest.raises(SystemExit) as refused:
        main(["compare", "--input", "nope"], comparison_runners=make_runners())

    assert "payment_outage" in str(refused.value)


def test_help_lists_the_compare_commands_for_both_frameworks(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])

    shown = capsys.readouterr().out
    assert "deskguard compare" in shown and "--framework crewai" in shown
