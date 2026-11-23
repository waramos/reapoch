"""`tt demo`, the overview that plain `tt` prints, and the hint after a run."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from ..demo import DEFAULTS
from ..paths import runs_dir
from ..store import RunReader
from . import envspec
from .read_cli import primary_result_text
from .supervisor import LaunchRequest, launch

# One line per command, so that the first screen answers "what can this do?".
# A test fails when a command the parser defines is missing here.
OVERVIEW = """\
tt records, compares and explains training runs, on this machine only.

Start here
  demo      train a tiny model with no GPU or download, and record it
  doctor    show the hardware and the backends tt can use
  run       run your own training command under supervision

Look at runs
  ls        list runs, newest first
  show      everything recorded about one run
  metrics   a metric's values over time
  logs      what the run printed, and its traceback
  diagnose  start here when asked what happened in a run
  compare   two or more runs side by side
  serve     the dashboard, in your browser

Run more
  resume stop wait status queue sweep

Share and keep
  export import pull remote report log-entry tag rm restore gc storage

Understand and reproduce
  analyses  results of model analyses, if any were run
  trace verify repro analyze preflight promote models models-rm

Set up
  env project config energy price grid region home reindex validate agent

Run `tt COMMAND -h` for the details of one command, `tt -h` for the full list.
"""

# The id's length makes this the longest line `tt run` prints; it fits 80 columns.
HINT = "  next: tt show {id}, tt metrics {id}, tt serve"


def env_label(spec: envspec.EnvSpec) -> str:
    """Environment label for launch messages."""
    return "the current environment" if spec.kind == "current" else spec.label()


def print_hint(run_id: str, *, always: bool = False) -> None:
    """Name the commands to try next, once a run has ended.

    Printed on stderr, beside the line that says the run ended. Scripts that
    pipe `tt run` get no hint, except from `tt demo`, whose point is the hint.
    """
    if always or sys.stdout.isatty():
        print(HINT.format(id=run_id), file=sys.stderr, flush=True)


def cmd_demo(args: argparse.Namespace) -> int:
    request = LaunchRequest(
        command=[sys.executable, "-m", "training_tracker.demo", *args.overrides],
        env_spec=envspec.EnvSpec("current"),
        project="demo",
        echo=False,
    )
    print(f"[tt] launching in {env_label(request.env_spec)}", file=sys.stderr, flush=True)
    result = launch(request)
    print(
        f"[tt] run {result.run_id} {result.state} (exit code {result.exit_code})",
        file=sys.stderr,
        flush=True,
    )
    run_dir = runs_dir() / result.run_id
    if run_dir.is_dir():
        summary = primary_result_text(RunReader(run_dir))
        if summary:
            print(f"  {summary}", file=sys.stderr, flush=True)
        print_hint(result.run_id, always=True)
    return 0 if result.state != "failed" else (result.exit_code or 1)


def register(sub: Any) -> None:
    p = sub.add_parser(
        "demo",
        help="train a tiny model with no GPU or download, and record it",
        description="Run a small training that needs only Python, as an ordinary supervised "
        "run in the project `demo`. The script is training_tracker/demo.py: copy it as a "
        "template for your own.",
        epilog="example: tt demo lr=0.5 epochs=4",
    )
    p.add_argument(
        "overrides",
        nargs="*",
        metavar="key=value",
        help="settings to change: "
        + ", ".join(f"{key} ({value})" for key, value in DEFAULTS.items()),
    )
    p.set_defaults(func=cmd_demo)
