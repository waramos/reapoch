"""How much disk a run takes, and how much a longer one like it would. Standard library only.

`run_usage` measures a run directory part by part. `forecast` takes a run that exists, however
short, and works out what a run with a given number of checkpoint saves would take under a
retention policy: the checkpoints from the size of one and the number the policy keeps, the
metrics and logs in proportion to the length of the training.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

from .._util import read_jsonl
from . import retention
from .gc import tree_size
from .reader import RunReader

__all__ = ["PARTS", "forecast", "run_usage"]

PARTS = ("checkpoints", "metrics", "logs", "artifacts", "other")
_LOGS = ("stdout.log", "stderr.log", "events.jsonl")


def _file_size(path: Path) -> int:
    try:
        info = os.lstat(path)
    except OSError:
        return 0
    return info.st_size if stat.S_ISREG(info.st_mode) else 0


def run_usage(reader: RunReader) -> dict[str, int]:
    """Bytes in each part of the run directory, and `total`. Nothing behind a link is counted."""
    paths = reader.paths
    sizes = {
        "checkpoints": tree_size(paths.checkpoints_dir),
        "metrics": tree_size(paths.metrics_dir),
        "logs": sum(_file_size(paths.root / name) for name in _LOGS),
        "artifacts": tree_size(paths.artifacts_dir),
    }
    total = tree_size(paths.root)
    sizes["other"] = max(0, total - sum(sizes.values()))
    sizes["total"] = total
    return sizes


def _policy_of(reader: RunReader, manifest: list[Any]) -> dict[str, Any]:
    """The retention policy the run used: its last note in the manifest, else its settings."""
    for record in reversed(manifest):
        if isinstance(record, dict) and isinstance(record.get("policy"), dict):
            return dict(record["policy"])
    recorded = reader.provenance().get("settings")
    recorded = recorded.get("checkpoints") if isinstance(recorded, dict) else None
    return dict(recorded) if isinstance(recorded, dict) else {}


def forecast(
    reader: RunReader,
    saves: int,
    *,
    keep_last: int | None = None,
    keep_every: int | None = None,
    keep_improved: bool | None = None,
    checkpoint_bytes: int | None = None,
) -> dict[str, Any]:
    """What a run like this one would take on disk if it saved `saves` checkpoints.

    The policy is the run's own unless given. The result says what each figure rests on, and
    raises ValueError when the run has no checkpoint to take a size from and none is given.
    """
    if saves < 1:
        raise ValueError("saves must be 1 or more")
    manifest = read_jsonl(reader.paths.checkpoint_manifest)
    history = retention.saves(manifest)
    present = reader.checkpoints()
    policy = _policy_of(reader, manifest)

    def setting(given: Any, name: str, default: Any) -> Any:
        value = policy.get(name) if given is None else given
        return default if value is None else value

    last = int(setting(keep_last, "keep_last", 3))
    every = int(setting(keep_every, "keep_every", 0))
    improved = bool(setting(keep_improved, "keep_improved", False))
    metric = policy.get("best_metric") or None
    mode = "max" if policy.get("mode") == "max" else "min"

    sizes = [entry["size"] for entry in present if isinstance(entry.get("size"), int)]
    sizes = sizes or [r["size"] for r in history if isinstance(r.get("size"), int)]
    if checkpoint_bytes is None:
        if not sizes:
            raise ValueError(
                "this run saved no checkpoint to take a size from; give the size of one"
            )
        checkpoint_bytes = max(sizes)

    count = retention.count_kept(saves, last, every)
    notes = []
    if last > 0:
        if metric:
            # The best is one more file unless it is already among the newest or the Nth.
            count = min(saves, count + 1)
        if improved:
            _, were_improved = retention.marks(history, 0, metric, mode)
            if metric and history:
                share = len(were_improved) / len(history)
                extra = round(share * saves)
                notes.append(
                    f"{len(were_improved)} of this run's {len(history)} saves improved on the "
                    f"ones before; the forecast assumes the same share, about {extra}. A longer "
                    "run improves less often towards its end, so read this as an upper figure"
                )
                count = min(saves, count + extra)
            else:
                notes.append(
                    "how many checkpoints will improve cannot be told without a best_metric "
                    "and a run to go by; they are not counted"
                )

    usage = run_usage(reader)
    # Metrics and logs grow with the length of the training. Artifacts (analysis results,
    # exported models) and the run's own records do not.
    ratio = saves / len(history) if history else 1.0
    if not history:
        notes.append("this run saved no checkpoint, so its metrics and logs are not scaled")
    parts = {
        "checkpoints": count * checkpoint_bytes,
        "metrics": round(usage["metrics"] * ratio),
        "logs": round(usage["logs"] * ratio),
        "artifacts": usage["artifacts"],
        "other": usage["other"],
    }
    return {
        "saves": saves,
        "policy": {"keep_last": last, "keep_every": every, "keep_improved": improved},
        "checkpoint_bytes": checkpoint_bytes,
        "checkpoints_kept": count,
        "reference_saves": len(history),
        "parts": parts,
        "total": sum(parts.values()),
        "every_checkpoint": saves * checkpoint_bytes,
        "notes": notes,
    }
