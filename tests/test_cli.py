"""The command line, run in-process with a perfect fake model: what it prints, its exit codes and its input checks."""

import re
from pathlib import Path

import pytest
from oracle_model import OracleModel

from deskguard.cli import main


@pytest.fixture(autouse=True)
def isolated_folder(tmp_path, monkeypatch):
    """Logs and run records go to a temporary folder, and no real key is read."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)


def test_help_shows_the_project_name_and_the_launch_commands(capsys):
    with pytest.raises(SystemExit) as leave:
        main(["--help"])

    shown = capsys.readouterr().out
    assert leave.value.code == 0 and "DeskGuard" in shown
    for command in ("deskguard run --scenario", "--max-calls", "--simulate-tool-failure", "--inject-flawed-draft", "deskguard interactive"):
        assert command in shown


def test_a_normal_run_prints_progress_and_a_summary_with_every_required_item_and_exits_with_zero(capsys):
    code = main(["run", "--scenario", "payment_outage", "--task", "Check today's tickets"], transport_for=OracleModel)

    shown = capsys.readouterr().out
    assert code == 0
    for expected in ("DeskGuard", "triage finished", "Status:      COMPLETED", "Task check:  PASSED", "OUTAGE declared",
                     "checkout-service", "d-2005", "Model calls:", "of 60 allowed", "Time:", "Tokens:", "Cost: $", "Run ID:"):
        assert expected in shown
    run_id = re.search(r"Run ID:\s+(\w+)", shown).group(1)
    assert Path("runs", f"{run_id}.json").is_file()  # the full report was saved


def test_a_low_call_limit_prints_the_stop_reason_and_exits_with_the_stopped_code(capsys):
    code = main(["run", "--scenario", "payment_outage", "--task", "x", "--max-calls", "4"], transport_for=OracleModel)

    shown = capsys.readouterr().out
    assert code == 3 and "Status:      STOPPED  (model-call limit of 4 reached)" in shown and "4 of 4 allowed" in shown


def test_a_simulated_tool_failure_prints_a_failed_task_check_with_the_reason_and_exits_with_one(capsys):
    code = main(["run", "--scenario", "payment_outage", "--task", "x", "--simulate-tool-failure"], transport_for=OracleModel)

    shown = capsys.readouterr().out
    assert code == 1 and "Task check:  FAILED" in shown and "Status:      FAILED" in shown


def test_the_labelled_flawed_draft_is_shown_in_the_summary(capsys):
    code = main(["run", "--scenario", "payment_outage", "--task", "x", "--inject-flawed-draft"], transport_for=OracleModel)

    assert code == 0 and "Test flaw:   TEST:" in capsys.readouterr().out


def test_two_tasks_given_together_run_at_the_same_time_and_the_output_shows_their_overlapping_times(capsys):
    code = main(["run", "--scenario", "payment_outage", "--task", "First task", "--scenario", "login_outage", "--task", "Second task"],
                transport_for=OracleModel)

    shown = capsys.readouterr().out
    assert code == 0 and shown.count("finished ===") == 2 and "ran concurrently" in shown
    assert "First task" in shown and "Second task" in shown


def test_an_unknown_scenario_a_missing_scenario_and_a_missing_key_are_refused_with_a_clear_message(capsys):
    with pytest.raises(SystemExit, match="Unknown scenario 'nope'"):
        main(["run", "--scenario", "nope", "--task", "x"], transport_for=OracleModel)
    with pytest.raises(SystemExit, match="Please give --scenario"):
        main(["run", "--task", "x"], transport_for=OracleModel)

    assert main(["run", "--scenario", "payment_outage", "--task", "x"]) == 2
    assert "OPENROUTER_API_KEY is not set" in capsys.readouterr().err


def test_interactive_mode_runs_task_after_task_until_the_user_quits(capsys):
    answers = iter(["payment_outage", "First", "nonsense", "control_no_outage", "", "quit"])

    code = main(["interactive"], transport_for=OracleModel, input_function=lambda prompt: next(answers))

    shown = capsys.readouterr().out
    assert code == 0 and shown.count("finished ===") == 2 and "Unknown scenario 'nonsense'" in shown
    assert "No outage declared." in shown
