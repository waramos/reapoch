"""The self-contained HTML report: no scripts, no external requests."""

from __future__ import annotations

from html import escape
from typing import Any

from ..probes.metrics import METRICS, metric_unit
from ..store.compare import _object
from ..store.reader import RunReader, _number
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
    has_differences,
    metric_order,
    notable_events,
    run_label,
    timing_ms,
    timing_rows,
    what_changed_line,
)
from .svg import Series, line_chart, plottable, stacked_bars

PALETTE = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#D55E00",
    "#8C8C8C",
    "#882255",
)

CSS = """
:root {
  --bg: #ffffff; --fg: #1b1f24; --muted: #5b6470; --card: #f6f8fa; --border: #d0d7de;
  --grid: #e3e7ec; --axis: #6b7480; --diff-bg: #fff3cd; --diff-fg: #7a5200;
%PALETTE%}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #14181d; --fg: #e6e9ed; --muted: #a2abb6; --card: #1c2128; --border: #343b45;
    --grid: #2b323b; --axis: #8d97a3; --diff-bg: #3b3012; --diff-fg: #f2cc60;
  }
}
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 16px 64px; background: var(--bg); color: var(--fg);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1040px; margin: 0 auto; }
h1 { font-size: 1.6rem; margin: 0 0 4px; }
h2 { font-size: 1.15rem; margin: 36px 0 10px; padding-bottom: 4px;
  border-bottom: 1px solid var(--border); }
h3 { font-size: 1rem; margin: 18px 0 6px; }
.lead { color: var(--muted); margin: 0 0 8px; }
.note { color: var(--muted); font-size: 0.9rem; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 0.9rem; }
th, td { text-align: left; padding: 5px 10px; border-bottom: 1px solid var(--border);
  vertical-align: top; }
th { color: var(--muted); font-weight: 600; white-space: nowrap; }
td.k { font-family: ui-monospace, Consolas, monospace; font-size: 0.85rem; }
td.v { font-family: ui-monospace, Consolas, monospace; font-size: 0.85rem; word-break: break-all; }
tr.diff td { background: var(--diff-bg); color: var(--diff-fg); }
tr.diff td:first-child::before { content: "\\2260  "; font-weight: 700; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 8px;
  padding: 10px 14px; margin: 8px 0; }
.card p { margin: 2px 0; }
.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 14px; }
.chart { width: 100%; height: auto; background: var(--card); border: 1px solid var(--border);
  border-radius: 8px; }
.chart .line { fill: none; stroke-width: 1.8; stroke-linejoin: round; stroke-linecap: round; }
.chart .grid { stroke: var(--grid); stroke-width: 1; }
.chart .axis { stroke: var(--axis); stroke-width: 1.2; }
.chart .tickmark { stroke: var(--axis); stroke-width: 1; }
.chart text { fill: var(--fg); font: 11px system-ui, sans-serif; }
.chart .tick { fill: var(--muted); }
.chart .axis-title { fill: var(--muted); font-size: 11px; }
.chart .chart-title { font-weight: 600; font-size: 13px; }
.chart .legend { font-size: 12px; }
%CLASSES%
.flag { display: inline-block; padding: 0 6px; border-radius: 4px; background: var(--diff-bg);
  color: var(--diff-fg); font-size: 0.8rem; margin-right: 4px; }
code { font-family: ui-monospace, Consolas, monospace; font-size: 0.9em; }
"""


def _css() -> str:
    root = "".join(f"  --c{i}: {color};\n" for i, color in enumerate(PALETTE))
    classes = "\n".join(
        f".chart .c{i} {{ stroke: var(--c{i}); }} .chart .dot.c{i} {{ fill: var(--c{i}); }} "
        f".chart .f{i} {{ fill: var(--c{i}); stroke: none; }}"
        for i in range(len(PALETTE))
    )
    return CSS.replace("%PALETTE%", root).replace("%CLASSES%", classes)


def _e(value: Any) -> str:
    return escape(str(value), quote=True)


def _table(headers: list[str], rows: list[list[str]], classes: list[str] | None = None) -> str:
    head = "".join(f"<th>{_e(h)}</th>" for h in headers)
    body = []
    for index, row in enumerate(rows):
        cls = f' class="{classes[index]}"' if classes and classes[index] else ""
        body.append(f"<tr{cls}>" + "".join(row) + "</tr>")
    return (
        f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def _td(value: Any, cls: str = "") -> str:
    attr = f' class="{cls}"' if cls else ""
    return f"<td{attr}>{_e(value)}</td>"


def _run_table(summaries: list[dict[str, Any]]) -> str:
    headers = [
        "Run",
        "Name",
        "State",
        "Backend",
        "Device",
        "Framework",
        "Duration",
        "Last step",
        "Flags",
    ]
    rows = []
    for s in summaries:
        flags = (
            "".join(f'<span class="flag">{_e(event_label(f))}</span>' for f in s["flags"]) or DASH
        )
        steps = s.get("last_step")
        rows.append(
            [
                _td(s["id"], "k"),
                _td(s.get("name") or DASH),
                _td(s["state"]),
                _td(backend_label(s, short=True)),
                _td(s.get("device_name") or DASH),
                _td(s.get("framework") or DASH),
                _td(fmt_duration(s.get("duration_s"))),
                _td(DASH if steps is None else steps),
                f"<td>{flags}</td>",
            ]
        )
    return _table(headers, rows)


def _questions(summaries: list[dict[str, Any]]) -> str:
    cards = []
    for s in summaries:
        if not (s.get("question") or s.get("prediction")):
            continue
        lines = [f"<strong>{_e(run_label(s))}</strong>"]
        if s.get("question"):
            lines.append(f"<p><em>Question:</em> {_e(s['question'])}</p>")
        if s.get("prediction"):
            lines.append(f"<p><em>Prediction:</em> {_e(s['prediction'])}</p>")
        cards.append(f'<div class="card">{"".join(lines)}</div>')
    if not cards:
        return ""
    return "<h2>Question and prediction</h2>" + "".join(cards)


def _metric_charts(readers: list[RunReader], summaries: list[dict[str, Any]]) -> str:
    all_series = [r.series() for r in readers]
    keys = metric_order({k for s in all_series for k in s})
    charts = []
    for key in keys:
        series = []
        for index, run_series in enumerate(all_series):
            # A step too large for a float, as a crafted file can hold, has no place on the axis.
            points = [
                (x, value)
                for step, _, value in run_series.get(key, [])
                if (x := _number(step)) is not None
            ]
            series.append(Series(run_label(summaries[index]), index, points))
        if not any(plottable(s.points) >= 2 for s in series):
            continue
        chart = line_chart(key, series, "step", key)
        if chart:
            charts.append(chart)
    if not charts:
        return "<h2>Metrics</h2><p class='note'>No metric has two or more points.</p>"
    return f'<h2>Metrics</h2><div class="charts">{"".join(charts)}</div>'


def _timing(readers: list[RunReader], comparison: dict[str, Any]) -> str:
    rows = []
    timings = timing_rows(readers, comparison)
    for label, t in timings:
        if not t["profiled_steps"]:
            continue
        segments = [("data", t["data"] * 1000)]
        segments += [(name, v * 1000) for name, v in t["phases"].items()]
        segments.append(("other", t["other"] * 1000))
        rows.append((label, segments))
    if not timings:
        return ""
    chart = stacked_bars("Profiled mean step time", rows, "ms") if rows else ""
    table = _table(
        [
            "Run / backend / framework",
            "Profiled total (ms)",
            "Profiled steps",
            "Synced",
            "Unprofiled wall time (ms)",
            "Unprofiled steps",
        ],
        [
            [
                _td(label),
                _td(timing_ms(t["total"])),
                _td(t["profiled_steps"]),
                _td(cell(t["synced"])),
                _td(timing_ms(t["step_time_unprofiled"])),
                _td(t["unprofiled_steps"]),
            ]
            for label, t in timings
        ],
    )
    note = (
        "<p class='note'>Mean over profiled steps, excluding the warm-up step. "
        "Profiled phases include added synchronisation when available; phases that were not "
        "synchronised may under-report device time. Unprofiled wall time has no added "
        "synchronisation and is weighted by the number of unprofiled steps.</p>"
    )
    return f'<h2>Step-time breakdown</h2><div class="charts">{chart}</div>{table}{note}'


def _telemetry(readers: list[RunReader], summaries: list[dict[str, Any]]) -> str:
    blocks = []
    for reader, summary in zip(readers, summaries, strict=True):
        records = reader.system()
        if not records:
            continue
        # A crafted file can hold anything: a sample whose time is not a number is left out, and
        # so is a reading that is not a number or too large for a float. A float that is not
        # finite stays: it breaks the line.
        times = [_number(record.get("t", 0.0)) for record in records]
        first = next((t for t in times if t is not None), 0.0)
        series: dict[str, list[tuple[float, float]]] = {}
        for t, record in zip(times, records, strict=True):
            if t is None:
                continue
            for key, value in _object(record.get("m")).items():
                if isinstance(value, float) or _number(value) is not None:
                    series.setdefault(key, []).append((t - first, float(value)))
        keys = ["gpu/util"]
        keys.append("proc/vram_mb" if "proc/vram_mb" in series else "gpu/vram_used_mb")
        keys.append("gpu/torch_allocated_mb")
        keys.extend(
            key
            for key in METRICS
            if key.startswith("gpu/")
            and key not in keys
            and not key.endswith("_mb")
            and key != "gpu/util"
        )
        charts = []
        for key in keys:
            points = series.get(key, [])
            if plottable(points) < 2:
                continue
            title = f"{key} ({run_label(summary)})"
            charts.append(
                line_chart(
                    title, [Series(key, 0, points)], "seconds", metric_unit(key) or key, height=220
                )
            )
        if any(charts):  # a chart of values further apart than a float holds is ""
            blocks.append(f'<div class="charts">{"".join(charts)}</div>')
    if not blocks:
        return ""
    return "<h2>System telemetry</h2>" + "".join(blocks)


def _diff_table(
    headers: list[str], rows: list[dict[str, Any]], several: bool, key_header: str
) -> str:
    body, classes = [], []
    for row in rows:
        cells = [_td(row["key"], "k")] + [_td(cell(v), "v") for v in row["values"]]
        body.append(cells)
        classes.append("diff" if several and row["differs"] else "")
    return _table([key_header, *headers], body, classes)


def _config(readers: list[RunReader], summaries: list[dict[str, Any]], comparison: dict) -> str:
    rows = comparison["config"]
    if not rows:
        return "<h2>Config</h2><p class='note'>No config recorded.</p>"
    several = len(readers) > 1
    note = (
        "<p class='note'>Rows marked ≠ differ between runs.</p>"
        if several and has_differences(rows)
        else ""
    )
    headers = [run_label(s) for s in summaries]
    return f"<h2>Config</h2>{note}{_diff_table(headers, rows, several, 'key')}"


def _provenance(readers: list[RunReader], summaries: list[dict[str, Any]], comparison: dict) -> str:
    several = len(readers) > 1
    headers = [run_label(s) for s in summaries]
    prov = comparison["provenance"]
    wanted = [
        ("Code", prov["code"]),
        # The headline can say that data differs; this table is where it says which.
        ("Data", prov.get("data")),
        ("Environment", prov["environment"]),
        ("Hardware", prov["hardware"]),
        ("Backend", prov["backend"]),
        ("Capabilities", capability_rows(readers)),
    ]
    parts = ["<h2>Provenance</h2>"]
    for title, rows in wanted:
        if rows:
            parts.append(f"<h3>{title}</h3>" + _diff_table(headers, rows, several, "field"))
    return "".join(parts)


def _since(event: dict[str, Any], start: float) -> str:
    """Seconds from `start` to the event, or a dash for a time that is not a number."""
    seconds = _number(event.get("t", start))
    if seconds is not None:
        seconds = _number(seconds - start)  # two times can be further apart than a float holds
    return DASH if seconds is None else fmt_num(seconds) + " s"


def _events(readers: list[RunReader], summaries: list[dict[str, Any]]) -> str:
    parts = []
    for reader, summary in zip(readers, summaries, strict=True):
        shown, total = notable_events(reader)
        if not shown:
            continue
        # Times count from the first one that is a number: a crafted file can hold anything.
        times = (_number(e.get("t")) for e in reader.events())
        start = next((t for t in times if t is not None), 0.0)
        rows = [
            [
                _td(_since(e, start), "k"),
                _td(event_label(e.get("type", "")), "k"),
                _td(event_fields(e), "v"),
            ]
            for e in shown
        ]
        note = f"<p class='note'>Showing {len(shown)} of {total} events.</p>"
        more = note if total > len(shown) else ""
        parts.append(
            f"<h3>{_e(run_label(summary))}</h3>" + _table(["t", "type", "fields"], rows) + more
        )
    if not parts:
        return ""
    return (
        "<h2>Notable events</h2>"
        + "".join(parts)
        + "<p class='note'>Reported fallbacks come from framework warning text; "
        "absence of a warning does not prove that no other operators fell back.</p>"
    )


def _comparison_cautions(comparison: dict) -> str:
    cautions = comparison.get("cautions") or []
    if not cautions:
        return ""
    items = "".join(
        f"<li>{_e(c['run'])} ({_e(c['section'])}): {_e(c['text'])}</li>" for c in cautions
    )
    return f"<h2>Cautions</h2><ul>{items}</ul>"


def _peaks(summaries: list[dict[str, Any]]) -> str:
    keys = sorted({key for summary in summaries for key in summary["peaks"]})
    if not keys:
        return ""
    headers = ["Metric", "Unit", *[run_label(s) for s in summaries]]
    rows = [
        [
            key,
            metric_unit(key),
            *[fmt_peak(s["peaks"].get(key)) for s in summaries],
        ]
        for key in keys
    ]
    return "<h2>Telemetry peaks</h2>" + _table(headers, [[_td(v) for v in row] for row in rows])


def build_html(
    readers: list[RunReader], generated: str, comparison: dict[str, Any] | None = None
) -> str:
    comparison = compare(readers) if comparison is None else comparison
    summaries = comparison["runs"]
    several = len(readers) > 1
    title = "Run report" if not several else f"Run comparison ({len(readers)} runs)"
    summary_line = what_changed_line(comparison) if several else ""
    sections = [
        f"<h1>{_e(title)}</h1>",
        f'<p class="lead">Generated {_e(generated)}</p>',
        _comparison_cautions(comparison),
        f'<p class="lead"><strong>{_e(summary_line)}</strong></p>' if summary_line else "",
        "<h2>Runs</h2>",
        _run_table(summaries),
        _questions(summaries),
        _metric_charts(readers, summaries),
        _timing(readers, comparison),
        _telemetry(readers, summaries),
        _peaks(summaries),
        _config(readers, summaries, comparison),
        _provenance(readers, summaries, comparison),
        _events(readers, summaries),
    ]
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        f"<title>{_e(title)}</title><style>{_css()}</style></head>\n"
        f"<body><main>{''.join(sections)}</main></body></html>\n"
    )
