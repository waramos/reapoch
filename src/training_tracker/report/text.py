"""Markdown output: the report companion and the experiment-log entry draft."""

from __future__ import annotations

import re
import time
from datetime import date, datetime
from typing import Any

from ..probes.metrics import metric_unit
from ..store.compare import _object, provenance_section
from ..store.reader import RunReader, _number
from ..store.shareable import shareable_argv
from ..store.summary import stale_duration_text, summarize
from .common import (
    DASH,
    backend_label,
    capability_rows,
    cell,
    compare,
    event_fields,
    event_label,
    fmt_duration,
    fmt_num,
    fmt_peak,
    last_values,
    metric_order,
    run_label,
    timing_ms,
    timing_rows,
    what_changed_line,
)

FLAG_EVENTS = ("backend_fallback", "op_cpu_fallback", "oom", "nonfinite_metric")


def _md(value: Any) -> str:
    text = cell(value) if not isinstance(value, str) else value
    return " ".join(text.split()).replace("|", "\\|")


def _row(values: list[Any]) -> str:
    return "| " + " | ".join(_md(v) for v in values) + " |"


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    return [_row(headers), "|" + "---|" * len(headers), *[_row(r) for r in rows]]


def _diff_rows(rows: list[dict[str, Any]], several: bool) -> list[list[Any]]:
    return [[("≠ " if several and r["differs"] else "") + r["key"], *r["values"]] for r in rows]


def _comparison_cautions(comparison: dict) -> list[str]:
    cautions = comparison.get("cautions") or []
    if not cautions:
        return []
    return [
        "## Cautions",
        "",
        *[f"- {_md(c['run'])} ({_md(c['section'])}): {_md(c['text'])}" for c in cautions],
        "",
    ]


def build_markdown(
    readers: list[RunReader], generated: str, comparison: dict[str, Any] | None = None
) -> str:
    comparison = compare(readers) if comparison is None else comparison
    summaries = comparison["runs"]
    several = len(readers) > 1
    labels = [run_label(s) for s in summaries]
    out = ["# Run report" if not several else f"# Run comparison ({len(readers)} runs)", ""]
    out += [f"Generated {generated}", ""]
    out += _comparison_cautions(comparison)
    if several:
        out += [f"**{what_changed_line(comparison)}**", ""]

    out += ["## Runs", ""]
    out += _table(
        [
            "Run",
            "Name",
            "State",
            "Backend",
            "Device",
            "Framework",
            "Duration",
            "Last step",
            "Flags",
        ],
        [
            [
                s["id"],
                s.get("name") or DASH,
                s["state"],
                backend_label(s, short=True),
                s.get("device_name") or DASH,
                s.get("framework") or DASH,
                fmt_duration(s.get("duration_s")),
                DASH if s.get("last_step") is None else s["last_step"],
                ", ".join(event_label(f) for f in s["flags"]) or DASH,
            ]
            for s in summaries
        ],
    )
    out.append("")

    for s in summaries:
        if s.get("question") or s.get("prediction"):
            out += [f"**{_md(run_label(s))}**", ""]
            if s.get("question"):
                out += [f"- Question: {_md(s['question'])}"]
            if s.get("prediction"):
                out += [f"- Prediction: {_md(s['prediction'])}"]
            out.append("")

    # The comparison holds each run's metric summary: its last values need no second reading.
    lasts: list[dict[str, float]] = [{} for _ in readers]
    for row in comparison["metrics"]:
        for last, entry in zip(lasts, row["values"], strict=True):
            if entry is not None:
                last[row["key"]] = entry["last"]
    keys = metric_order({k for last in lasts for k in last})
    out += ["## Metrics (last value)", ""]
    if keys:
        out += _table(
            ["Metric", *labels],
            [[k] + [fmt_num(last[k]) if k in last else DASH for last in lasts] for k in keys],
        )
    else:
        out.append("No metrics were logged.")
    out.append("")

    peak_keys = sorted({key for summary in summaries for key in summary["peaks"]})
    if peak_keys:
        out += ["## Telemetry peaks", ""]
        out += _table(
            ["Metric", "Unit", *labels],
            [
                [
                    key,
                    metric_unit(key),
                    *[fmt_peak(s["peaks"].get(key)) for s in summaries],
                ]
                for key in peak_keys
            ],
        )
        out.append("")

    timings = timing_rows(readers, comparison)
    if timings:
        names: list[str] = []
        for _, t in timings:
            for name in t.get("phases", {}):
                if name not in names:
                    names.append(name)
        out += [
            "## Step time (ms)",
            "",
            "Profiled phases include added synchronisation when available; unprofiled "
            "wall time has no added synchronisation. Warm-up is excluded from profiled means.",
            "",
        ]
        out += _table(
            [
                "Run / backend / framework",
                "profiled total",
                "data",
                *names,
                "other",
                "profiled steps",
                "synced",
                "unprofiled wall time",
                "unprofiled steps",
            ],
            [
                [
                    label,
                    timing_ms(t["total"]),
                    timing_ms(t["data"]),
                    *[timing_ms(t["phases"].get(n)) for n in names],
                    timing_ms(t["other"]),
                    t["profiled_steps"],
                    t["synced"],
                    timing_ms(t["step_time_unprofiled"]),
                    t["unprofiled_steps"],
                ]
                for label, t in timings
            ],
        )
        out.append("")

    if any("op_cpu_fallback" in s["flags"] for s in summaries):
        out += [
            "Reported fallbacks are read from framework warning text; "
            "absence of a warning does not prove that no other operators fell back.",
            "",
        ]

    config = comparison["config"]
    out += ["## Config" if not several else "## Config (≠ marks differences)", ""]
    if config:
        out += _table(["key", *labels], _diff_rows(config, several))
    else:
        out.append("No config recorded.")
    out.append("")

    out += ["## Provenance" if not several else "## Provenance (≠ marks differences)", ""]
    sections = list(comparison["provenance"].items()) + [("capabilities", capability_rows(readers))]
    for name, rows in sections:
        if rows:
            out += [f"### {name.capitalize()}", ""]
            out += _table(["field", *labels], _diff_rows(rows, several))
            out.append("")
    return "\n".join(out).rstrip() + "\n"


# --- experiment-log entry ---------------------------------------------------------


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "run"


def run_date(summary: dict[str, Any]) -> date:
    created = _number(summary.get("created"))
    if created is not None:
        try:
            return datetime.fromtimestamp(created).date()
        except (ValueError, OverflowError, OSError):
            pass  # a time no calendar date holds; on Windows, also one before 1970
    return date.today()


# The longest file name that Linux, macOS and Windows file systems all take.
MAX_FILENAME = 255


def log_filename(reader: RunReader) -> str:
    summary = summarize(reader)
    day = run_date(summary).isoformat()
    name = summary.get("name")
    # A name that is not text, as a crafted run's can be, or too long for a file name gives
    # way to the run id.
    slug = slugify(name) if isinstance(name, str) and name else ""
    if not slug or len(f"{day}-{slug}.md") > MAX_FILENAME:
        slug = slugify(reader.id)
    return f"{day}-{slug}.md"


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def _text(value: Any) -> str:
    """The value if it is text, else "": a crafted run can hold anything where text belongs."""
    return value if isinstance(value, str) else ""


def build_log_entry(reader: RunReader, baseline: RunReader | None) -> str:
    summary = summarize(reader)
    meta = reader.meta()
    provenance = reader.provenance()
    day = run_date(summary).isoformat()
    question = _text(summary.get("question")).strip()
    prediction = _text(summary.get("prediction")).strip()
    title = _one_line(question) if question else (_text(summary.get("name")) or reader.id)

    commit_text = _text(summary.get("commit"))[:12] or "none"
    if summary.get("dirty"):
        commit_text += " (uncommitted changes)"
    seed = provenance_section(provenance, "seed").get("value")
    seed_text = "not recorded" if seed is None else str(seed)
    env_kind = summary.get("environment_kind") or "unknown"
    env_name = summary.get("environment") or "unknown"
    # Used inside sentences ("... for 4 min on rocm"), so a short form.
    backend = (
        backend_label(summary, short=True) if summary.get("backend") else "an unverified backend"
    )
    device = summary.get("device_name") or "unknown device"

    steps = summary.get("last_step")
    # Not how many steps were taken: a script that counts from 0 has taken one more.
    step_text = "no step was logged" if steps is None else f"the last step logged was {steps}"
    duration = fmt_duration(summary.get("duration_s"))
    duration_text = "an unknown time" if duration == DASH else duration
    if summary["state"] == "stale":  # to its last write: nobody saw it end
        duration_text = stale_duration_text(summary, fmt_duration, short=True) or "an unknown time"

    launch = reader.launch()
    # A command that is not a list, or overrides that are not an object, are not recorded.
    recorded = (launch.get("command"), provenance_section(provenance, "command").get("argv"))
    command = shareable_argv(next((c for c in recorded if isinstance(c, list) and c), []))
    command_text = " ".join(str(c) for c in command) or "(command not recorded)"
    overrides = _object(provenance_section(provenance, "config_sources").get("overrides"))
    override_text = ", ".join(f"{k}={cell(v)}" for k, v in overrides.items()) or "none overridden"

    lasts = last_values(reader)
    base_lasts = last_values(baseline) if baseline else {}
    metric_rows = [
        f"| {_md(k)} | "
        f"{fmt_num(base_lasts[k]) if baseline and k in base_lasts else DASH} | "
        f"{fmt_num(lasts[k])} |"
        for k in metric_order(set(lasts) | set(base_lasts))
        if k in lasts
    ]
    if not metric_rows:
        metric_rows = [f"| _no metrics logged_ | {DASH} | {DASH} |"]

    events = reader.events()
    flag_bullets = []
    for name in FLAG_EVENTS:
        found = [e for e in events if e.get("type") == name]
        if found:
            detail = "; ".join(sorted({event_fields(e) for e in found if event_fields(e)})[:3])
            flag_bullets.append(
                f"- `{event_label(name)}` x{len(found)}" + (f": {_md(detail)}" if detail else "")
            )
    flags_block = ("\n".join(flag_bullets) + "\n\n") if flag_bullets else ""

    snags = []
    for event in events:
        kind = event.get("type")
        if kind == "op_cpu_fallback":
            snags.append(
                f"- Reported fallbacks (framework warning): `{event.get('op', 'unknown')}`"
            )
        elif kind == "backend_fallback":
            snags.append(
                f"- Backend fallback: requested `{event.get('requested')}`, "
                f"used `{event.get('used')}`"
            )
        elif kind == "oom":
            snags.append(f"- Out of memory: {_md(event_fields(event))}")
    snags = list(dict.fromkeys(snags))
    if any(e.get("type") == "op_cpu_fallback" for e in events):
        snags.append("- Warning text does not prove that no other operators fell back.")
    snag_text = "\n".join(snags) if snags else "- <none recorded; add anything that cost you time>"

    question_text = question or "<state the question this run answers>"
    prediction_text = prediction or (
        "_No prediction was recorded before this run. Write one now and mark it as written "
        "after the fact._"
    )
    project = meta.get("project") or "unsorted"
    return f"""# {day} — {title}

**Project:** {project} · **Mode:** build · **Time spent:** <hrs — fill in>
**Commit:** `{commit_text}` · **Environment:** `{env_kind}:{env_name}` · **Seed:** `{seed_text}`
**Run:** `{reader.id}` · **Backend:** {backend} on {device} · **State:** {summary["state"]}

## Question

{question_text}

## Prediction — *write this before running anything*

{prediction_text}

**Confidence:** <1–5 — fill in>

## What I actually did

Ran for {duration_text} on {backend}; {step_text}.

```
{command_text}
```

Config that differed from defaults or mattered: {override_text}

## Result

| Metric | Baseline | This run |
|---|---|---|
{chr(10).join(metric_rows)}

{flags_block}## Prediction vs. result

- [ ] Matched
- [ ] Directionally right, magnitude off
- [ ] Wrong — and here's what I had misunderstood: <...>

## What this changes

<...>

## Next

<...>

---

## Snags & environment notes

{snag_text}
"""


def timestamp() -> str:
    return time.strftime("%Y-%m-%d_%H%M%S")


__all__ = ["build_log_entry", "build_markdown", "log_filename", "timestamp"]
