"""Markdown output: the report companion and the experiment-log entry draft."""

from __future__ import annotations

import re
import time
from datetime import date, datetime
from typing import Any

from ..store.reader import RunReader
from ..store.shareable import shareable_argv
from .common import (
    DASH,
    capability_rows,
    cell,
    compare,
    event_fields,
    fmt_duration,
    fmt_num,
    last_values,
    metric_order,
    notable_events,
    run_label,
    summarize,
    timing_breakdown,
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
    return ["## Cautions", "", *[
        f"- {_md(c['run'])} ({_md(c['section'])}): {_md(c['text'])}" for c in cautions
    ], ""]


def build_markdown(readers: list[RunReader], generated: str) -> str:
    comparison = compare(readers)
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
        ["Run", "Name", "State", "Backend", "Device", "Framework", "Duration", "Steps", "Flags"],
        [
            [
                s["id"],
                s.get("name") or DASH,
                s["state"],
                s.get("backend") or DASH,
                s.get("device_name") or DASH,
                s.get("framework") or DASH,
                fmt_duration(s.get("duration_s")),
                DASH if s.get("last_step") is None else s["last_step"],
                ", ".join(s["flags"]) or DASH,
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

    lasts = [last_values(r) for r in readers]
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

    timings = [timing_breakdown(r) for r in readers]
    if any(timings):
        names: list[str] = []
        for t in timings:
            for name in t.get("phases", {}):
                if name not in names:
                    names.append(name)
        out += ["## Step time (ms, mean over profiled steps)", ""]
        out += _table(
            ["Run", "total", "data", *names, "other"],
            [
                [
                    label,
                    fmt_num(t["total"] * 1000),
                    fmt_num(t["data"] * 1000),
                    *[fmt_num(t["phases"][n] * 1000) if n in t["phases"] else DASH for n in names],
                    fmt_num(t["other"] * 1000),
                ]
                for label, t in zip(labels, timings, strict=True)
                if t
            ],
        )
        out.append("")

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
    created = summary.get("created")
    if isinstance(created, (int, float)):
        return datetime.fromtimestamp(created).date()
    return date.today()


def log_filename(reader: RunReader) -> str:
    summary = summarize(reader)
    return f"{run_date(summary).isoformat()}-{slugify(str(summary.get('name') or reader.id))}.md"


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def build_log_entry(reader: RunReader, baseline: RunReader | None) -> str:
    summary = summarize(reader)
    meta = reader.meta()
    provenance = reader.provenance()
    day = run_date(summary).isoformat()
    question = (summary.get("question") or "").strip()
    prediction = (summary.get("prediction") or "").strip()
    title = _one_line(question) if question else str(summary.get("name") or reader.id)

    commit = summary.get("commit")
    commit_text = commit[:12] if commit else "none"
    if summary.get("dirty"):
        commit_text += " (uncommitted changes)"
    seed = (provenance.get("seed") or {}).get("value")
    seed_text = "not recorded" if seed is None else str(seed)
    env_kind = summary.get("environment_kind") or "unknown"
    env_name = summary.get("environment") or "unknown"
    backend = summary.get("backend") or "unknown backend"
    device = summary.get("device_name") or "unknown device"

    steps = summary.get("last_step")
    step_text = "an unknown number of" if steps is None else str(steps)
    duration = fmt_duration(summary.get("duration_s"))
    duration_text = "an unknown time" if duration == DASH else duration

    launch = reader.launch()
    command = shareable_argv(
        launch.get("command") or (provenance.get("command") or {}).get("argv") or []
    )
    command_text = " ".join(str(c) for c in command) or "(command not recorded)"
    overrides = (provenance.get("config_sources") or {}).get("overrides") or {}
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
                f"- `{name}` x{len(found)}" + (f": {_md(detail)}" if detail else "")
            )
    flags_block = ("\n".join(flag_bullets) + "\n\n") if flag_bullets else ""

    snags = []
    for event in events:
        kind = event.get("type")
        if kind == "op_cpu_fallback":
            snags.append(f"- Operator fell back to CPU: `{event.get('op', 'unknown')}`")
        elif kind == "backend_fallback":
            snags.append(
                f"- Backend fallback: requested `{event.get('requested')}`, "
                f"used `{event.get('used')}`"
            )
        elif kind == "oom":
            snags.append(f"- Out of memory: {_md(event_fields(event))}")
    snags = list(dict.fromkeys(snags))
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

{step_text} steps in {duration_text} on {backend}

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


__all__ = ["build_log_entry", "build_markdown", "log_filename", "notable_events", "timestamp"]
