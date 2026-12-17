"""Inline SVG charts. Styled by CSS classes defined in the page, so no colours live here."""

from __future__ import annotations

import math
from dataclasses import dataclass
from html import escape

from .common import fmt_num, nice_ticks

MAX_POINTS = 600
PALETTE_SIZE = 8
Point = tuple[float, float]


@dataclass
class Series:
    label: str
    color: int
    points: list[Point]


def segments(points: list[Point]) -> list[list[Point]]:
    """Split at non-finite values so the line breaks instead of bridging a gap."""
    out: list[list[Point]] = []
    current: list[Point] = []
    for x, y in points:
        if math.isfinite(x) and math.isfinite(y):
            current.append((x, y))
        elif current:
            out.append(current)
            current = []
    if current:
        out.append(current)
    return out


def downsample(points: list[Point], limit: int = MAX_POINTS) -> list[Point]:
    """Reduce to about `limit` points, keeping the min and max of every bucket."""
    if len(points) <= limit or limit < 4:
        return points
    buckets = limit // 2
    size = len(points) / buckets
    out: list[Point] = [points[0]]
    for index in range(buckets):
        chunk = points[int(index * size) : int((index + 1) * size)]
        if not chunk:
            continue
        low = min(chunk, key=lambda p: p[1])
        high = max(chunk, key=lambda p: p[1])
        for point in sorted({low, high}, key=lambda p: p[0]):
            if point != out[-1]:
                out.append(point)
    if out[-1] != points[-1]:
        out.append(points[-1])
    return out


def prepare(points: list[Point]) -> list[list[Point]]:
    segs = segments(points)
    total = sum(len(s) for s in segs) or 1
    return [downsample(s, max(4, MAX_POINTS * len(s) // total)) for s in segs]


def plottable(points: list[Point]) -> int:
    return sum(len(s) for s in segments(points))


def _polyline(segs: list[list[Point]], px, py, color: int) -> str:
    parts = []
    for seg in segs:
        if len(seg) == 1:
            x, y = seg[0]
            parts.append(
                f'<circle class="dot c{color}" cx="{px(x):.1f}" cy="{py(y):.1f}" r="2.5"/>'
            )
        else:
            coords = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in seg)
            parts.append(f'<polyline class="line c{color}" points="{coords}"/>')
    return "".join(parts)


def line_chart(
    title: str,
    series: list[Series],
    x_title: str,
    y_title: str,
    width: int = 640,
    height: int = 280,
) -> str:
    """One line per series. Returns "" when nothing can be drawn."""
    prepared = [(s, prepare(s.points)) for s in series]
    flat = [p for _, segs in prepared for seg in segs for p in seg]
    if not flat:
        return ""
    x_low, x_high = min(p[0] for p in flat), max(p[0] for p in flat)
    y_low, y_high = min(p[1] for p in flat), max(p[1] for p in flat)
    x_ticks, y_ticks = nice_ticks(x_low, x_high), nice_ticks(y_low, y_high)
    x_low, x_high = min(x_low, x_ticks[0]), max(x_high, x_ticks[-1])
    y_low, y_high = min(y_low, y_ticks[0]), max(y_high, y_ticks[-1])
    if x_high == x_low:
        x_low, x_high = x_low - 1, x_high + 1
    if y_high == y_low:
        y_low, y_high = y_low - 1, y_high + 1
    if math.isinf(x_high - x_low) or math.isinf(y_high - y_low):
        return ""  # values further apart than a float holds cannot be scaled to the page

    left, right, top = 64, 14, 30
    legend_h = 18 * len(series) + 6
    plot_bottom = height - 50
    total_h = height + legend_h
    plot_w = width - left - right
    plot_h = plot_bottom - top

    def px(x: float) -> float:
        return left + (x - x_low) / (x_high - x_low) * plot_w

    def py(y: float) -> float:
        return plot_bottom - (y - y_low) / (y_high - y_low) * plot_h

    out = [
        f'<svg class="chart" viewBox="0 0 {width} {total_h}" role="img" '
        f'aria-label="{escape(title)}" xmlns="http://www.w3.org/2000/svg">',
        f'<text class="chart-title" x="{left}" y="18">{escape(title)}</text>',
    ]
    for tick in y_ticks:
        if y_low <= tick <= y_high:
            out.append(
                f'<line class="grid" x1="{left}" y1="{py(tick):.1f}" '
                f'x2="{width - right}" y2="{py(tick):.1f}"/>'
                f'<text class="tick" x="{left - 6}" y="{py(tick) + 4:.1f}" '
                f'text-anchor="end">{escape(fmt_num(tick))}</text>'
            )
    for tick in x_ticks:
        if x_low <= tick <= x_high:
            out.append(
                f'<line class="tickmark" x1="{px(tick):.1f}" y1="{plot_bottom}" '
                f'x2="{px(tick):.1f}" y2="{plot_bottom + 4}"/>'
                f'<text class="tick" x="{px(tick):.1f}" y="{plot_bottom + 17}" '
                f'text-anchor="middle">{escape(fmt_num(tick))}</text>'
            )
    out.append(
        f'<line class="axis" x1="{left}" y1="{plot_bottom}" x2="{width - right}" '
        f'y2="{plot_bottom}"/><line class="axis" x1="{left}" y1="{top}" x2="{left}" '
        f'y2="{plot_bottom}"/>'
    )
    out.append(
        f'<text class="axis-title" x="{left + plot_w / 2:.1f}" y="{plot_bottom + 38}" '
        f'text-anchor="middle">{escape(x_title)}</text>'
        f'<text class="axis-title" transform="translate(14 {top + plot_h / 2:.1f}) rotate(-90)" '
        f'text-anchor="middle">{escape(y_title)}</text>'
    )
    for item, segs in prepared:
        out.append(_polyline(segs, px, py, item.color % PALETTE_SIZE))
    legend_top = plot_bottom + 50
    for index, item in enumerate(series):
        y = legend_top + 18 * index
        color = item.color % PALETTE_SIZE
        out.append(
            f'<line class="line c{color}" x1="{left}" y1="{y}" x2="{left + 22}" y2="{y}"/>'
            f'<text class="legend" x="{left + 30}" y="{y + 4}">{escape(item.label)}</text>'
        )
    out.append("</svg>")
    return "".join(out)


def stacked_bars(
    title: str,
    rows: list[tuple[str, list[tuple[str, float]]]],
    unit: str,
    width: int = 760,
) -> str:
    """One horizontal stacked bar per row. Each row is (label, [(segment, value), ...])."""
    rows = [
        (label, [(n, v) for n, v in segs if v > 0 and math.isfinite(v)]) for label, segs in rows
    ]
    longest = max((sum(v for _, v in segs) for _, segs in rows), default=0.0)
    if not 0 < longest < math.inf:  # finite parts can add up to more than a float holds
        return ""
    names: list[str] = []
    for _, segs in rows:
        for name, _ in segs:
            if name not in names:
                names.append(name)
    left, right, top, bar_h, gap = 190, 24, 30, 24, 16
    plot_w = width - left - right
    ticks = nice_ticks(0.0, longest)
    x_high = max(longest, ticks[-1])
    plot_bottom = top + len(rows) * (bar_h + gap)
    legend_top = plot_bottom + 50
    height = legend_top + 18 * ((len(names) + 3) // 4) + 6

    def px(x: float) -> float:
        return left + x / x_high * plot_w

    out = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{escape(title)}" xmlns="http://www.w3.org/2000/svg">',
        f'<text class="chart-title" x="{left}" y="18">{escape(title)}</text>',
    ]
    for tick in ticks:
        if 0 <= tick <= x_high:
            out.append(
                f'<line class="grid" x1="{px(tick):.1f}" y1="{top - 4}" x2="{px(tick):.1f}" '
                f'y2="{plot_bottom}"/><text class="tick" x="{px(tick):.1f}" '
                f'y="{plot_bottom + 15}" text-anchor="middle">{escape(fmt_num(tick))}</text>'
            )
    for index, (label, segs) in enumerate(rows):
        y = top + index * (bar_h + gap)
        out.append(
            f'<text class="tick" x="{left - 8}" y="{y + bar_h / 2 + 4:.1f}" '
            f'text-anchor="end">{escape(label)}</text>'
        )
        cursor = 0.0
        for name, value in segs:
            color = names.index(name) % PALETTE_SIZE
            out.append(
                f'<rect class="bar f{color}" x="{px(cursor):.1f}" y="{y}" '
                f'width="{max(px(cursor + value) - px(cursor), 0.5):.1f}" height="{bar_h}">'
                f"<title>{escape(name)}: {escape(fmt_num(value))} {escape(unit)}</title></rect>"
            )
            cursor += value
    out.append(
        f'<line class="axis" x1="{left}" y1="{plot_bottom}" x2="{width - right}" '
        f'y2="{plot_bottom}"/><text class="axis-title" x="{left + plot_w / 2:.1f}" '
        f'y="{plot_bottom + 34}" text-anchor="middle">{escape(unit)} per step</text>'
    )
    for index, name in enumerate(names):
        x = left + (index % 4) * 140
        y = legend_top + 18 * (index // 4)
        out.append(
            f'<rect class="bar f{index % PALETTE_SIZE}" x="{x}" y="{y - 9}" width="14" '
            f'height="12"/><text class="legend" x="{x + 20}" y="{y + 2}">{escape(name)}</text>'
        )
    out.append("</svg>")
    return "".join(out)
