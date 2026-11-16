"""Building blocks for analysis reports. Standard library only.

A `report` result is a list of blocks: tiles, curves, a heat map, bars, an
image gallery, highlighted tokens, a table, or a paragraph. The dashboard has
one renderer for each block type, so a new analysis that describes its output
with blocks needs no dashboard code.

    from training_tracker.analysis import blocks

    blocks.report(
        sink, "ablation-encoder", "Unit ablation: encoder.2",
        summary="Removing the 5 most important units raises the loss by 12%.",
        blocks=[
            blocks.bars([{"label": "unit 3", "value": 0.41}], value_label="loss increase"),
            blocks.curves([{"label": "by importance", "x": [0, 1, 2], "y": [1.0, 1.4, 1.9]}],
                          x_label="units removed", y_label="loss"),
        ],
    )

Block data is plain JSON. Text is always shown as text, never as markup.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

__all__ = [
    "bars",
    "curves",
    "gallery",
    "heatmap",
    "report",
    "table",
    "text",
    "tiles",
    "tokens",
    "validate",
]

BLOCK_TYPES = ("tiles", "curves", "heatmap", "bars", "gallery", "tokens", "table", "text")

# Limits keep a result small enough to load in a browser.
MAX_BLOCKS = 40
MAX_SERIES = 24
MAX_POINTS = 5000
MAX_MATRIX = 200
MAX_ITEMS = 400
MAX_TEXT = 2000


def _optional(block: dict[str, Any], **fields: Any) -> dict[str, Any]:
    block.update({key: value for key, value in fields.items() if value not in (None, "", [])})
    return block


def tiles(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Headline figures. Each item: `{"label", "value", "note"?}`."""
    return {"type": "tiles", "items": [dict(item) for item in items]}


def curves(
    series: Sequence[dict[str, Any]],
    x_label: str,
    y_label: str = "",
    title: str = "",
    log_y: bool = False,
    markers: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Line chart. Each series: `{"label", "x": [...], "y": [...]}`; `None` in `y` is a gap."""
    block = {"type": "curves", "x_label": x_label, "series": [dict(s) for s in series]}
    return _optional(block, y_label=y_label, title=title, log_y=log_y or None,
                     markers=[dict(m) for m in markers or []])  # fmt: skip


def heatmap(
    rows: Sequence[str],
    cols: Sequence[str],
    matrix: Sequence[Sequence[float | None]],
    title: str = "",
    row_label: str = "",
    col_label: str = "",
    signed: bool = False,
    show_values: bool | None = None,
) -> dict[str, Any]:
    """Matrix of values. `signed` centres a diverging colour map on zero."""
    block = {
        "type": "heatmap",
        "rows": [str(r) for r in rows],
        "cols": [str(c) for c in cols],
        "matrix": [list(row) for row in matrix],
        "signed": bool(signed),
    }
    return _optional(block, title=title, row_label=row_label, col_label=col_label,
                     show_values=show_values)  # fmt: skip


def bars(
    items: Sequence[dict[str, Any]],
    title: str = "",
    value_label: str = "",
    signed: bool = False,
    max: float | None = None,
) -> dict[str, Any]:
    """Horizontal bars. Each item: `{"label", "value", "note"?}`.

    `max` fixes the positive bound (symmetric for signed bars). Renderers clamp
    absolute value / max to 100%; without it they scale to the largest value.
    """
    block = {"type": "bars", "items": [dict(item) for item in items], "signed": bool(signed)}
    return _optional(block, title=title, value_label=value_label, max=max)


def gallery(groups: Sequence[dict[str, Any]], title: str = "") -> dict[str, Any]:
    """Groups of images. Each group: `{"title", "note"?, "items": [{"image_key", "caption"?}]}`.

    `image_key` names an image passed to `report(..., images={key: tensor})`.
    """
    block = {"type": "gallery", "groups": [dict(group) for group in groups]}
    return _optional(block, title=title)


def tokens(items: Sequence[dict[str, Any]], title: str = "", signed: bool = True) -> dict[str, Any]:
    """Text with a score per token. Each item: `{"label"?, "tokens": [...], "scores": [...]}`."""
    block = {"type": "tokens", "items": [dict(item) for item in items], "signed": bool(signed)}
    return _optional(block, title=title)


def table(columns: Sequence[str], rows: Sequence[Sequence[Any]], title: str = "") -> dict[str, Any]:
    block = {"type": "table", "columns": [str(c) for c in columns], "rows": [list(r) for r in rows]}
    return _optional(block, title=title)


def text(body: str) -> dict[str, Any]:
    """A paragraph of plain text."""
    return {"type": "text", "text": str(body)}


def _fail(index: int, message: str) -> None:
    raise ValueError(f"block {index}: {message}")


def validate(data: dict[str, Any], image_keys: Sequence[str] = ()) -> dict[str, Any]:
    """Check a report's data and return it. Raises `ValueError` naming the first problem."""
    summary = data.get("summary", "")
    if not isinstance(summary, str) or len(summary) > MAX_TEXT:
        raise ValueError("summary must be a string of at most 2000 characters")
    blocks_ = data.get("blocks")
    if not isinstance(blocks_, list) or len(blocks_) > MAX_BLOCKS:
        raise ValueError(f"blocks must be a list of at most {MAX_BLOCKS} blocks")
    known = set(image_keys)
    for index, block in enumerate(blocks_):
        if not isinstance(block, dict) or block.get("type") not in BLOCK_TYPES:
            _fail(index, f"type must be one of {', '.join(BLOCK_TYPES)}")
        kind = block["type"]
        if kind == "curves":
            series = block.get("series")
            if not isinstance(series, list) or not 1 <= len(series) <= MAX_SERIES:
                _fail(index, f"curves need 1 to {MAX_SERIES} series")
            for entry in series:
                x, y = entry.get("x"), entry.get("y")
                if not isinstance(x, list) or not isinstance(y, list) or len(x) != len(y):
                    _fail(index, "each series needs x and y lists of equal length")
                if len(x) > MAX_POINTS:
                    _fail(index, f"a series may hold at most {MAX_POINTS} points")
        elif kind == "heatmap":
            rows, cols, matrix = block.get("rows"), block.get("cols"), block.get("matrix")
            if not all(isinstance(v, list) for v in (rows, cols, matrix)):
                _fail(index, "a heatmap needs rows, cols and matrix lists")
            if len(rows) > MAX_MATRIX or len(cols) > MAX_MATRIX:
                _fail(index, f"a heatmap may be at most {MAX_MATRIX} x {MAX_MATRIX}")
            if len(matrix) != len(rows) or any(len(row) != len(cols) for row in matrix):
                _fail(index, "matrix shape must match rows x cols")
        elif kind in ("tiles", "bars"):
            if kind == "bars" and "max" in block:
                bound = block["max"]
                if (
                    isinstance(bound, bool)
                    or not isinstance(bound, (int, float))
                    or not math.isfinite(bound)
                    or bound <= 0
                ):
                    _fail(index, "bars max must be finite and positive")
            items = block.get("items")
            if not isinstance(items, list) or len(items) > MAX_ITEMS:
                _fail(index, f"{kind} need a list of at most {MAX_ITEMS} items")
            if any("label" not in item or "value" not in item for item in items):
                _fail(index, f"each {kind} item needs a label and a value")
        elif kind == "gallery":
            groups = block.get("groups")
            if not isinstance(groups, list):
                _fail(index, "a gallery needs a list of groups")
            count = 0
            for group in groups:
                for item in group.get("items", []):
                    count += 1
                    if known and item.get("image_key") not in known:
                        _fail(index, f"gallery refers to unknown image {item.get('image_key')!r}")
            if count > MAX_ITEMS:
                _fail(index, f"a gallery may hold at most {MAX_ITEMS} images")
        elif kind == "tokens":
            items = block.get("items")
            if not isinstance(items, list) or len(items) > MAX_ITEMS:
                _fail(index, f"tokens need a list of at most {MAX_ITEMS} items")
            for item in items:
                if len(item.get("tokens", [])) != len(item.get("scores", [])):
                    _fail(index, "tokens and scores must have the same length")
        elif kind == "table":
            columns, rows = block.get("columns"), block.get("rows")
            if not isinstance(columns, list) or not isinstance(rows, list):
                _fail(index, "a table needs columns and rows")
            if len(rows) > MAX_ITEMS or any(len(row) != len(columns) for row in rows):
                _fail(index, "table rows must match the columns, at most 400 rows")
        elif kind == "text":
            body = block.get("text")
            if not isinstance(body, str) or len(body) > MAX_TEXT:
                _fail(index, f"text must be a string of at most {MAX_TEXT} characters")
    return data


def report(
    sink: Any,
    name: str,
    title: str,
    summary: str,
    blocks: Sequence[dict[str, Any]],
    params: dict[str, Any] | None = None,
    images: dict[str, Any] | None = None,
    seconds: float | None = None,
    image_scale: int = 1,
) -> dict[str, Any]:
    """Validate a report and record it through `sink`. Returns its data.

    With `sink=None` nothing is written and the data is still returned, which
    is how analyses are called when only the numbers are wanted.
    """
    data = validate({"summary": summary, "blocks": list(blocks)}, list(images or {}))
    if sink is not None:
        sink.record(
            "report",
            name,
            data,
            title=title,
            params=params,
            images=images,
            seconds=seconds,
            image_scale=image_scale,
        )
    return data
