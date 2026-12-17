"""Formatting and data helpers shared by the HTML and Markdown reports."""

from __future__ import annotations

import json
import math
from typing import Any

from ..store.compare import (
    _object,
    backend_label,
    compare,
    current_backend,
    summarize,
    timing_breakdown,
)
from ..store.reader import RunReader, _number

# Events that the notable-events section leaves out.
QUIET_EVENTS = ("run_start", "run_end", "checkpoint")
MAX_EVENTS = 30
DASH = "—"


def short_id(run_id: str) -> str:
    return run_id[-9:]


def run_label(summary: dict[str, Any]) -> str:
    return f"{short_id(summary['id'])} {summary.get('name') or ''}".strip()


def timing_rows(
    readers: list[RunReader], comparison: dict[str, Any] | None = None
) -> list[tuple[str, dict[str, Any]]]:
    """One labelled row per backend/framework stretch, never a mixed mean.

    `comparison`, the result of `compare(readers)`, saves reading the runs again.
    """
    if comparison is None:
        summaries = [summarize(r) for r in readers]
        timings = [timing_breakdown(r) for r in readers]
    else:
        summaries, timings = comparison["runs"], comparison["timing"]
    rows = []
    for summary, timing in zip(summaries, timings, strict=True):
        for index, segment in enumerate(timing.get("segments", [])):
            backend = segment.get("backend") or "backend not verified"
            framework = segment.get("framework") or "framework not recorded"
            label = f"{run_label(summary)} / {backend} / {framework}"
            label += f" ({summary['backend_status']}, segment {index + 1})"
            rows.append((label, segment))
    return rows


def timing_ms(value: float | None) -> str:
    return DASH if value is None else fmt_num(value * 1000)


def event_label(kind: str) -> str:
    return "reported fallbacks" if kind == "op_cpu_fallback" else kind


def fmt_num(value: float) -> str:
    """Compact number: 4 significant digits, no trailing noise."""
    if value != value:
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 1e6 or magnitude < 1e-3:
        text = f"{value:.3e}"
        mantissa, exponent = text.split("e")
        mantissa = mantissa.rstrip("0").rstrip(".")
        return f"{mantissa}e{int(exponent):+d}"
    text = f"{value:.4g}"
    if "e" in text:
        text = f"{value:.0f}"
    return text


def fmt_peak(value: Any) -> str:
    """A recorded peak as `fmt_num` shows it, or a dash for one that is not a number."""
    return fmt_num(value) if isinstance(value, float) or _number(value) is not None else DASH


def fmt_value(value: Any) -> str:
    """Display a config or provenance value as short text."""
    if value is None:
        return DASH
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return fmt_num(value)
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


def fmt_duration(seconds: float | None) -> str:
    # Two finite times can be further apart than a float holds, as a crafted run's are.
    if _number(seconds) is None:
        return DASH
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, secs = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


def nice_ticks(low: float, high: float, target: int = 5) -> list[float]:
    """About `target` round tick values covering [low, high]."""
    if not (math.isfinite(low) and math.isfinite(high)):
        return [0.0, 1.0]
    if high == low:
        pad = abs(low) * 0.1 or 1.0
        low, high = low - pad, high + pad
    raw = (high - low) / max(target - 1, 1)
    # Values can span more than a float holds, or less than it can divide: no round steps.
    power = 10 ** math.floor(math.log10(raw)) if 0 < raw < math.inf else 0
    if not power:
        return [0.0, 1.0]
    fraction = raw / power
    step = next(f for f in (1, 2, 2.5, 5, 10) if fraction <= f) * power
    first = math.ceil(low / step - 1e-9) * step
    ticks = []
    value = first
    while value <= high + step * 1e-9 and len(ticks) < 20:
        ticks.append(round(value, 12))
        value += step
    return ticks or [low, high]


def metric_order(keys: set[str] | list[str]) -> list[str]:
    """Keys containing "loss" first, then the rest, each group sorted."""
    return sorted(keys, key=lambda k: ("loss" not in k.lower(), k))


def cell(value: Any) -> str:
    return fmt_value(value)


def notable_events(reader: RunReader) -> tuple[list[dict], int]:
    """Events worth showing (capped) and the total number before the cap."""
    events = [e for e in reader.events() if e.get("type") not in QUIET_EVENTS]
    return events[:MAX_EVENTS], len(events)


def event_fields(event: dict) -> str:
    return " ".join(f"{k}={fmt_value(v)}" for k, v in event.items() if k not in ("type", "t"))


def capability_rows(readers: list[RunReader]) -> list[dict[str, Any]]:
    caps = [_object(current_backend(r.provenance()).get("capabilities")) for r in readers]
    names = sorted({k for c in caps for k in c if k != "errors"})
    rows = []
    for name in names:
        values = [c.get(name) for c in caps]
        rows.append(
            {"key": name, "values": values, "differs": any(v != values[0] for v in values[1:])}
        )
    return rows


def has_differences(rows: list[dict[str, Any]]) -> bool:
    return any(row["differs"] for row in rows)


def what_changed_line(comparison: dict[str, Any]) -> str:
    changed = comparison["what_changed"]
    if not changed:
        return "No differences in config, code, data, environment, hardware or backend."
    return "What differs: " + ", ".join(changed) + "."


def last_values(reader: RunReader) -> dict[str, float]:
    return {k: v["last"] for k, v in reader.summary().items()}


__all__ = [
    "DASH",
    "MAX_EVENTS",
    "QUIET_EVENTS",
    "backend_label",
    "capability_rows",
    "cell",
    "compare",
    "event_fields",
    "event_label",
    "fmt_duration",
    "fmt_num",
    "fmt_value",
    "has_differences",
    "last_values",
    "metric_order",
    "nice_ticks",
    "notable_events",
    "run_label",
    "short_id",
    "summarize",
    "timing_breakdown",
    "timing_ms",
    "timing_rows",
    "what_changed_line",
]
