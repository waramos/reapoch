"""Run summaries for the command line and dashboard, including live progress."""

from __future__ import annotations

import time
from typing import Any

from .compare import summarize as stored_summary
from .layout import TERMINAL_STATES
from .reader import RunReader


def summarize(reader: RunReader) -> dict[str, Any]:
    row = stored_summary(reader)
    if row["state"] not in TERMINAL_STATES:
        points = reader.scalars()
        if points:
            step = points[-1].get("step", row["last_step"])
            row["last_step"] = step if isinstance(step, int) else row["last_step"]
        if row["started_at"] is not None:
            row["duration_s"] = max(0.0, time.time() - row["started_at"])
    return row
