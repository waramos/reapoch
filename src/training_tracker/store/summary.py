"""Run summaries for the command line and dashboard, including live progress."""

from __future__ import annotations

import time
from typing import Any

from .compare import summarize as stored_summary
from .layout import TERMINAL_STATES
from .reader import RunReader, _number, without_aborted_resumes


def summarize(reader: RunReader) -> dict[str, Any]:
    row = stored_summary(reader)
    live = row["state"] not in TERMINAL_STATES
    # A run whose process was killed has an end the supervisor wrote and no last step, which
    # only the script's own ending records. The points it logged are still there.
    if live or row["last_step"] is None:
        points = reader.scalars()
        if points:
            step = points[-1].get("step", row["last_step"])
            if isinstance(step, int) and not isinstance(step, bool):
                row["last_step"] = step
    if live and row["started_at"] is not None:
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
        if _number(stamp) is None:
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


def remaining_estimate(reader: RunReader, info: dict[str, Any]) -> dict[str, float | int] | None:
    """A rough time left for a running run: training time per epoch done, times epochs to go.

    None whenever it cannot be known: the run is not running, the config holds no whole
    number of epochs, no `epoch` metric was logged, or the epochs are already done.
    """
    if info["state"] != "running":
        return None
    total = reader.config().get("epochs")
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        return None
    points = reader.series(["epoch"]).get("epoch")
    if not points:
        return None
    done = points[-1][2]
    if done != done or done < 1 or done >= total or done != int(done):
        return None
    # The tracker's own training time, not wall time since the start: a run that was paused
    # and resumed would otherwise count the pause as slow epochs.
    trained = training_duration(reader, info["duration_s"])
    if trained is None or trained <= 0:
        return None
    # The run is partway through a later epoch, whose time is not an epoch's cost. Take the
    # pace from the moment the last epoch was first logged and subtract what the current epoch
    # has already used.
    logged_at = next(t for _, t, value in points if value == done)
    into_epoch = max(0.0, min(trained, time.time() - logged_at)) if logged_at else 0.0
    done = int(done)
    per_epoch = (trained - into_epoch) / done
    if per_epoch <= 0:
        return None
    return {
        "seconds": max(0.0, per_epoch * (total - done) - into_epoch),
        "epochs_done": done,
        "epochs_total": total,
        "training_s": per_epoch * done,
    }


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
