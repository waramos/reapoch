"""Reading declared metric directions, primary metrics, and tasks. Standard library only."""

from __future__ import annotations

import math
from typing import Any

from .._util import read_json, read_jsonl
from .reader import RunReader


def _checkpoint_policy_metric(reader: RunReader) -> tuple[str, str] | None:
    """Return `(best_metric, mode)` from the run's recorded checkpoint policy, if any."""
    # The manifest holds what the script last asked for; provenance holds the
    # startup settings. A manifest policy record with an empty `best_metric`
    # means the script turned best-metric tracking off.
    for record in reversed(read_jsonl(reader.paths.checkpoint_manifest)):
        policy = record.get("policy") if isinstance(record, dict) else None
        if isinstance(policy, dict):
            name = policy.get("best_metric")
            mode = policy.get("mode")
            if isinstance(name, str) and name and mode in ("min", "max"):
                return name, mode
            return None
    recorded = reader.provenance().get("settings")
    checkpoints = recorded.get("checkpoints") if isinstance(recorded, dict) else None
    if isinstance(checkpoints, dict):
        name = checkpoints.get("best_metric")
        mode = checkpoints.get("mode")
        if isinstance(name, str) and name and mode in ("min", "max"):
            return name, mode
    return None


def load(reader: RunReader) -> dict[str, Any]:
    """Load a run's metric and task declarations without guessing or raising."""
    task: str | None = None
    primary: str | None = None
    metrics: dict[str, dict[str, Any]] = {}

    raw = read_json(reader.paths.declarations_json)
    if isinstance(raw, dict):
        raw_task = raw.get("task")
        if isinstance(raw_task, str) and raw_task:
            task = raw_task
        raw_primary = raw.get("primary")
        if isinstance(raw_primary, str) and raw_primary:
            primary = raw_primary
        raw_metrics = raw.get("metrics")
        if isinstance(raw_metrics, dict):
            for name, entry in raw_metrics.items():
                if not isinstance(name, str) or not name or not isinstance(entry, dict):
                    continue
                direction = entry.get("direction")
                if direction not in ("min", "max"):
                    continue
                split = entry.get("split")
                reduction = entry.get("reduction")
                unit = entry.get("unit")
                metrics[name] = {
                    "direction": direction,
                    "split": split if split in ("train", "val", "test") else None,
                    "reduction": reduction if isinstance(reduction, str) else None,
                    "unit": unit if isinstance(unit, str) else None,
                    "source": "declared",
                }

    policy = _checkpoint_policy_metric(reader)
    if policy is not None:
        name, mode = policy
        if name not in metrics:
            metrics[name] = {
                "direction": mode,
                "split": None,
                "reduction": None,
                "unit": None,
                "source": "checkpoint policy",
            }

    return {"task": task, "primary": primary, "metrics": metrics}


def best(reader: RunReader, name: str) -> dict[str, Any] | None:
    """Return the best finite value and step of `name` by its declared direction."""
    info = load(reader)["metrics"].get(name)
    if info is None:
        return None
    direction = info["direction"]
    points = reader.series([name]).get(name, [])
    best_value: float | None = None
    best_step: int | None = None
    for step, _, value in points:
        if not math.isfinite(value):
            continue
        if (
            best_value is None
            or (direction == "min" and value < best_value)
            or (direction == "max" and value > best_value)
        ):
            best_value = value
            best_step = step
    if best_value is None or best_step is None:
        return None
    return {
        "value": best_value,
        "step": best_step,
        "direction": direction,
        "source": info["source"],
    }


def primary_result(reader) -> dict | None:
    """Return the declared primary metric's best value for listings."""
    declared = reader.declarations()
    primary = declared["primary"]
    if primary in declared["metrics"]:
        found = reader.best(primary)
        if found is not None:
            return {
                "metric": primary,
                "value": found["value"],
                "step": found["step"],
                "kind": "best",
            }
    return None
