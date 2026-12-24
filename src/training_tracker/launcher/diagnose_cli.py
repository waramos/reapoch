"""`tt diagnose`: facts about one run, read from its files. It runs nothing."""

from __future__ import annotations

import argparse
import textwrap
from typing import Any

from ..store.diagnose import diagnose
from .read_cli import json_document

SECTIONS = (
    ("completion", "completion"),
    ("numbers", "numbers"),
    ("backend", "backend"),
    ("declared", "declared metrics"),
    ("validation", "validation"),
    ("curves", "curve facts"),
    ("step_time", "step time"),
)

_CHECK_LABELS = {
    "completion.state": "how the run ended",
    "completion.stop": "whether a graceful stop was requested",
    "completion.failure": "why a failed run stopped",
    "completion.failure_location": "where the traceback happened",
    "numbers.nonfinite": "whether any metric turned NaN or infinite",
    "backend.reported": "which device backend the run reported",
    "backend.operator_fallbacks": "whether any operators fell back to CPU",
    "declared.best_values": "best values of declared metrics",
    "declared.checkpoint": "checkpoint at the primary metric's best step",
    "validation.logged": "whether validation metrics were logged",
    "curves.last_quarter": "metric change over the final quarter",
    "curves.split_gap": "the gap between training and validation",
    "step_time.breakdown": "where step time was spent",
}


def render(report: dict[str, Any]) -> str:
    """The report as text: one short sentence for each fact, then what was not assessed."""
    lines = [f"diagnosis of {report['run']}"]
    for key, title in SECTIONS:
        section = report[key]
        lines.append(f"\n{title}")
        for fact in section["facts"]:
            lines.append(_wrap(f"{fact['text']} [{fact['source']}]"))
        if not section["facts"]:
            lines.append("  nothing could be assessed; see the last section.")
    lines.append("\nnot assessed")
    if report["not_assessed"]:
        for item in report["not_assessed"]:
            label = _CHECK_LABELS.get(item["check"], item["check"])
            lines.append(_wrap(f"{label}{_subject(item)}: {item['reason']}"))
    else:
        lines.append("  nothing")
    checks = report["checks"]
    partly = checks.get("partly") or 0
    lines.append(
        f"  {checks['ran']} of {checks['total']} checks could run"
        + (f", {partly} of them only in part (listed above)" if partly else "")
    )
    run = report["run"]
    lines.append(f"\n  next: tt metrics {run} NAME for a curve,")
    lines.append(f"    tt compare {run} OTHER to set it beside another run")
    return "\n".join(lines)


def _wrap(text: str) -> str:
    """A line cut to fit an 80-column terminal, with a path or name left whole."""
    return textwrap.fill(
        text,
        width=78,
        initial_indent="  ",
        subsequent_indent="    ",
        break_long_words=False,
        break_on_hyphens=False,
    )


def _subject(item: dict[str, Any]) -> str:
    from ..store.diagnose import data

    return f" ({data(item['metric'])})" if item.get("metric") else ""


def cmd_diagnose(args: argparse.Namespace) -> int:
    from .cli import _resolve, _tilde, _without_home

    report = diagnose(_resolve(args.run))
    if args.json:
        print(json_document(_without_home(report)))
    else:
        print(_tilde(render(report)))
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser(
        "diagnose",
        help="start here when asked what happened in a run",
        description="Read a run's files and report facts with their evidence: how it ended, "
        "non-finite numbers, the backend, declared metrics and their best values, "
        "validation, curve numbers and step time. It gives no verdict and does not guess "
        "what a metric means from its name. It runs nothing and touches no device.",
        epilog="examples:\n  tt diagnose latest\n  tt diagnose latest --json",
    )
    p.add_argument("run", help="run id, unique part of one, or name")
    p.add_argument("--json", action="store_true", help="print strict JSON")
    p.set_defaults(func=cmd_diagnose)
