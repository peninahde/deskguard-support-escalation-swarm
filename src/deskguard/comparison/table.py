"""Runs the comparison (every input through every framework) and builds the results table."""

from collections.abc import Awaitable, Callable

from deskguard.comparison.common import ComparisonRow

Runner = Callable[[str], Awaitable[ComparisonRow]]


async def run_comparison(inputs: list[str], runners: dict[str, Runner]) -> list[ComparisonRow]:
    raise NotImplementedError


def format_table(rows: list[ComparisonRow]) -> str:
    raise NotImplementedError


def format_markdown(rows: list[ComparisonRow]) -> str:
    raise NotImplementedError
