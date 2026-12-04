"""Run summaries for the command line and dashboard, including live progress."""

from __future__ import annotations

import time
from typing import Any

from .compare import summarize as stored_summary
from .layout import TERMINAL_STATES
from .reader import RunReader, without_aborted_resumes


def summarize(reader: RunReader) -> dict[str, Any]:
    row = stored_summary(reader)
    if row["state"] not in TERMINAL_STATES:
        points = reader.scalars()
        if points:
            step = points[-1].get("step", row["last_step"])
            row["last_step"] = step if isinstance(step, int) else row["last_step"]
        if row["started_at"] is not None:
            row["duration_s"] = max(0.0, time.time() - row["started_at"])
    if row["state"] == "stale":
        row["last_write_at"] = reader.last_activity() or None
    return row


def training_duration(reader: RunReader, wall_seconds: float | None) -> float | None:
    """Exclude pauses when the run has a complete history of training stretches."""
    start = None
    total = 0.0
    stretches = 0
    for event in without_aborted_resumes(reader.events()):
        stamp = event.get("t")
        if event.get("type") not in ("run_start", "resume", "run_end"):
            continue
        if not isinstance(stamp, (int, float)):
            return wall_seconds
        if event["type"] in ("run_start", "resume"):
            if start is not None:
                return wall_seconds
            start = stamp
        else:
            if start is None or stamp < start:
                return wall_seconds
            total += stamp - start
            stretches += 1
            start = None
    if start is not None:
        if reader.state() != "running":
            return wall_seconds
        total += max(0.0, time.time() - start)
        stretches += 1
    return total if stretches else wall_seconds


def stale_duration_text(info: dict[str, Any], formatter, short: bool = False) -> str | None:
    """Describe a stale run's observed duration and the age of its last write.

    `short` gives the duration alone, for a table cell: the state column already says
    stale, and a sentence there pushes every other column off the screen.
    """
    stamp = info.get("last_write_at")
    if info["state"] != "stale" or stamp is None:
        return None
    started = info["started_at"]
    duration = formatter(max(0.0, stamp - started)) if started is not None else "unknown"
    if short:
        return f"about {duration}"
    return f"about {duration}; last wrote {formatter(max(0.0, time.time() - stamp))} ago"
