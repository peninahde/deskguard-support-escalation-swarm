"""Terminal colours, kept tiny and dependency-free. Colour is used only when the output is a real terminal, so pipes, files and
tests get plain text. Set NO_COLOR to turn it off, or FORCE_COLOR to turn it on."""

import os
import shutil
import sys
import textwrap

RESET = "\033[0m"
CODES = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33", "blue": "34", "magenta": "35", "cyan": "36",
         "bright_red": "91", "bright_green": "92", "bright_yellow": "93", "bright_blue": "94", "bright_cyan": "96"}


def color_enabled(stream=None) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    stream = stream or sys.stdout
    return bool(getattr(stream, "isatty", lambda: False)()) and os.environ.get("TERM") != "dumb"


def paint(text: str, *styles: str, enabled: bool = True) -> str:
    if not enabled or not styles:
        return text
    return "".join(f"\033[{CODES[style]}m" for style in styles) + text + RESET


def terminal_width(limit: int = 100) -> int:
    return max(60, min(shutil.get_terminal_size((100, 24)).columns, limit))


def wrap_field(label: str, value: str, width: int, label_width: int = 13) -> list[str]:
    """`label  value` with a long value wrapped under itself, so the values stay in one column."""
    lines = textwrap.wrap(value, width=max(width - label_width, 20), break_long_words=False, break_on_hyphens=False) or [""]
    return [label.ljust(label_width) + lines[0]] + [" " * label_width + line for line in lines[1:]]
