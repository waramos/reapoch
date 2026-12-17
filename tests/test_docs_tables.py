"""Every row of a Markdown table in the docs renders inside its table."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DELIMITER = re.compile(r"^\|(\s*:?-+:?\s*\|)+$")


def stray_rows(text: str) -> list[int]:
    """Line numbers of rows that no table holds.

    A blank line or a line of text ends a table, and a row after it is shown as text.
    """
    lines = text.splitlines()
    stray: list[int] = []
    in_table = False
    fence = None
    for number, line in enumerate(lines, 1):
        stripped = line.strip()
        if fence:
            fence = None if stripped.startswith(fence) else fence
            continue
        if stripped.startswith(("```", "~~~")):
            fence, in_table = stripped[:3], False
            continue
        if not stripped.startswith("|"):
            in_table = False
        elif not in_table:
            following = lines[number].strip() if number < len(lines) else ""
            in_table = bool(DELIMITER.match(following))
            if not in_table:
                stray.append(number)
    return stray


PAGES = [
    *sorted((REPO_ROOT / "docs").glob("*.md")),
    REPO_ROOT / "ARCHITECTURE.md",
    REPO_ROOT / "README.md",
]


@pytest.mark.parametrize("path", PAGES, ids=lambda path: path.name)
def test_every_table_row_renders_inside_its_table(path):
    assert stray_rows(path.read_text(encoding="utf-8")) == []


def test_a_blank_line_inside_a_table_is_caught():
    text = "| a | b |\n|---|---|\n| 1 | 2 |\n\nA note.\n| 3 | 4 |\n"
    assert stray_rows(text) == [6]
