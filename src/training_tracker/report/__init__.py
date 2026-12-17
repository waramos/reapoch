"""Static reports: a self-contained HTML page plus Markdown companion, and log-entry drafts."""

from __future__ import annotations

from pathlib import Path

from .._util import private_mkdir
from ..paths import tt_home
from ..store.compare import compare
from ..store.reader import RunReader
from .page import build_html
from .text import MAX_FILENAME, build_log_entry, build_markdown, log_filename, timestamp

__all__ = ["write_log_entry", "write_report"]


def _write(path: Path, text: str) -> None:
    if path.parent.resolve().is_relative_to(tt_home().resolve()):
        private_mkdir(path.parent)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    # JSON text can hold a lone surrogate, which UTF-8 cannot encode: it is written as "?",
    # as `tt` prints it.
    with open(path, "w", encoding="utf-8", errors="replace", newline="\n") as handle:
        handle.write(text)


def write_report(readers: list[RunReader], output: Path | None = None) -> tuple[Path, Path]:
    """Write `<name>.html` and `<name>.md` for the runs and return both paths."""
    if not readers:
        raise ValueError("write_report needs at least one run")
    stamp = timestamp()
    if output is None:
        html_path = Path.cwd() / f"tt-report_{stamp}.html"
    else:
        output = Path(output)
        if output.suffix.lower() == ".html":
            html_path = output
        else:
            html_path = output / f"tt-report_{stamp}.html"
    md_path = html_path.with_suffix(".md")
    generated = stamp.replace("_", " ")
    # One comparison serves both documents: it reads every run's files several times.
    comparison = compare(readers)
    _write(html_path, build_html(readers, generated, comparison))
    _write(md_path, build_markdown(readers, generated, comparison))
    return html_path, md_path


def _free_path(path: Path) -> Path:
    if not path.exists():
        return path
    counter = 2
    while True:
        end = f"-{counter}{path.suffix}"
        # A name as long as a file name can be gives the end of its stem to the counter.
        candidate = path.with_name(path.stem[: MAX_FILENAME - len(end)] + end)
        if not candidate.exists():
            return candidate
        counter += 1


def write_log_entry(
    reader: RunReader, baseline: RunReader | None = None, output: Path | None = None
) -> Path:
    """Draft an experiment-log entry. Never overwrites: a taken name gets `-2`, `-3`, ..."""
    name = log_filename(reader)
    if output is None:
        path = Path.cwd() / "docs" / "log" / name
    else:
        output = Path(output)
        path = output if output.suffix.lower() == ".md" else output / name
    path = _free_path(path)
    _write(path, build_log_entry(reader, baseline))
    return path
