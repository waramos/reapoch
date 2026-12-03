"""Which checkpoints a retention policy keeps. Standard library only.

The rule lives in one place because three parts have to agree on it: the run, which deletes
checkpoints as it trains; `tt gc`, which must not remove what a run was told to keep; and the
storage forecast, which counts what a planned run would keep.

A policy keeps, of the checkpoints a run has saved:

- the newest `keep_last` (0 keeps every one, and nothing is ever deleted),
- the best by `best_metric`, when one is named,
- every `keep_every`-th save, counted from the first (0 for none), and
- with `keep_improved`, each one that was the best so far when it was saved.

Which save was the Nth, and which improved, is read from the manifest, where every save is a
line in the order it happened and a deleted checkpoint's line stays. Nothing extra is stored.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

__all__ = ["count_kept", "kept", "marks", "saves", "score"]


def score(entry: dict[str, Any], metric: str | None) -> float | None:
    """The entry's value for `metric`, or None when it has no finite one."""
    if not metric:
        return None
    value = (entry.get("metrics") or {}).get(metric)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:  # a whole number too large to be a float
        return None


def saves(records: Iterable[Any]) -> list[dict[str, Any]]:
    """Every save a manifest records, in the order written, deleted checkpoints included."""
    return [
        record
        for record in records
        if isinstance(record, dict) and isinstance(record.get("file"), str)
    ]


def marks(
    history: Sequence[dict[str, Any]], keep_every: int, metric: str | None, mode: str
) -> tuple[set[str], set[str]]:
    """The files that were an Nth save, and the files that improved on every save before them."""
    nth: set[str] = set()
    improved: set[str] = set()
    best: float | None = None
    for number, record in enumerate(history, start=1):
        name = record["file"]
        # A step saved again, as after a resume, is judged by its newest save.
        nth.discard(name)
        improved.discard(name)
        if keep_every > 0 and number % keep_every == 0:
            nth.add(name)
        value = score(record, metric)
        if value is not None and (
            best is None or (value < best if mode == "min" else value > best)
        ):
            best = value
            improved.add(name)
    return nth, improved


def kept(
    present: Sequence[dict[str, Any]],
    history: Sequence[dict[str, Any]],
    *,
    keep_last: int,
    keep_every: int = 0,
    keep_improved: bool = False,
    best_metric: str | None = None,
    mode: str = "min",
) -> dict[str, str]:
    """For each checkpoint in `present` (oldest first) that the policy keeps, the reason."""
    if keep_last <= 0:
        return {entry["file"]: "every checkpoint is kept" for entry in present}
    reasons = {entry["file"]: "newest" for entry in present[-keep_last:]}
    scored = [(score(entry, best_metric), entry["file"]) for entry in present]
    scored = [pair for pair in scored if pair[0] is not None]
    if scored:
        pick = min if mode == "min" else max
        reasons.setdefault(pick(scored, key=lambda pair: pair[0])[1], "best")
    if keep_every > 0 or keep_improved:
        nth, improved = marks(history, keep_every, best_metric, mode)
        for entry in present:
            name = entry["file"]
            if name in nth:
                reasons.setdefault(name, f"one of every {keep_every}")
            elif keep_improved and name in improved:
                reasons.setdefault(name, "improved when saved")
    return reasons


def count_kept(total: int, keep_last: int, keep_every: int = 0) -> int:
    """How many of `total` saves are left at the end for being new or an Nth save.

    The best checkpoint and the ones that improved depend on how the metric moves, so they are
    not counted here.
    """
    if keep_last <= 0:
        return max(0, total)
    numbers = set(range(max(1, total - keep_last + 1), total + 1))
    if keep_every > 0:
        numbers.update(range(keep_every, total + 1, keep_every))
    return len(numbers)
