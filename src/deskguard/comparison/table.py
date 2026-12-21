"""Runs the comparison (every input through every framework) and builds the results table."""

from collections.abc import Awaitable, Callable

from deskguard.comparison.common import ComparisonRow
from deskguard.logging_setup import redact
from deskguard.style import paint

Runner = Callable[[str], Awaitable[ComparisonRow]]
COLUMNS = ("Input", "Framework", "Success", "Model calls", "Time (s)", "Tokens")


async def run_comparison(inputs: list[str], runners: dict[str, Runner]) -> list[ComparisonRow]:
    """One row per input and framework, one run after another so timings do not disturb each other.
    A runner that crashes becomes a failed row, so one problem does not hide the other rows."""
    if not inputs or not runners:
        raise ValueError("Give at least one input and one framework to compare")
    rows = []
    for scenario in inputs:
        for framework, run in runners.items():
            try:
                rows.append(await run(scenario))
            except Exception as problem:
                rows.append(ComparisonRow(framework=framework, scenario=scenario, success=False, status="failed",
                                          reason=redact(f"{type(problem).__name__}: {problem}"), model_calls=0, call_limit=0,
                                          seconds=0.0, prompt_tokens=0, completion_tokens=0, cost=0.0))
    return rows


def _cells(row: ComparisonRow) -> tuple[str, ...]:
    success = "yes" if row.success else f"no ({row.status})"
    return (row.scenario, row.framework, success, str(row.model_calls), f"{row.seconds:.1f}", f"{row.total_tokens:,}")


def format_table(rows: list[ComparisonRow], color: bool = False) -> str:
    """Aligned columns; on a terminal the header is bold and each success is green or red (padding is done before colouring)."""
    lines = [COLUMNS, *(_cells(row) for row in rows)]
    widths = [max(len(line[column]) for line in lines) for column in range(len(COLUMNS))]
    shown = []
    for number, line in enumerate(lines):
        cells = [cell.ljust(width) for cell, width in zip(line, widths)]
        if color and number == 0:
            cells = [paint(cell, "bold", enabled=True) for cell in cells]
        elif color:
            cells[2] = paint(cells[2], "bright_green" if rows[number - 1].success else "bright_red", enabled=True)
        shown.append("  ".join(cells).rstrip())
    return "\n".join(shown)


def format_markdown(rows: list[ComparisonRow]) -> str:
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join("---" for _ in COLUMNS) + "|"]
    lines += ["| " + " | ".join(_cells(row)) + " |" for row in rows]
    return "\n".join(lines)
