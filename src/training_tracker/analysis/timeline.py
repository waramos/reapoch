"""Repeat small measurements over saved checkpoints without changing the model.

Only scalar measurements are stored. Inputs and intermediate activations stay
in memory, and bounded batches are reused at each checkpoint for comparison.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from itertools import islice
from typing import Any

import torch

from . import (
    Context,
    Sink,
    Skip,
    batch_size,
    blocks,
    call_model,
    prepare_metric,
    require,
    timer,
    to_device,
)
from .hooks import _unshared, capture, intervene, preserved, unit_axis
from .patching import _limit, _score

_CHEAP = ("metric", "loss", "dead_units", "ablation")


def _slice(batch: Any, count: int) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch[:count] if batch.dim() else batch
    if isinstance(batch, Mapping):
        return {key: _slice(value, count) for key, value in batch.items()}
    if isinstance(batch, (tuple, list)):
        return type(batch)(_slice(value, count) for value in batch)
    return batch


def _batches(ctx: Context, max_batches: int, max_samples: int) -> list[Any]:
    loader = ctx.loader
    if loader is None:
        if ctx.inputs is None:
            raise Skip("timeline needs loader or inputs in the analysis context")
        loader = [(ctx.inputs, ctx.targets)]
    batches, count = [], 0
    for batch in islice(loader, max_batches):
        size = batch_size(batch)
        if not size:
            continue
        size = min(size, max_samples - count)
        batches.append(to_device(_slice(batch, size), ctx.device))
        count += size
        if count >= max_samples:
            break
    if not batches:
        raise Skip("timeline received no examples")
    return batches


def _inputs(batch: Any) -> Any:
    return batch[0] if isinstance(batch, (list, tuple)) else batch


def _has_targets(batch: Any) -> bool:
    return (
        isinstance(batch, (tuple, list))
        and len(batch) >= 2
        and isinstance(batch[1], torch.Tensor)
        and batch[1].dim() > 0
        and len(batch[1]) == batch_size(batch)
        and batch[1].numel() == batch_size(batch)
    )


def _measurement_kind(ctx: Context, batches: list[Any]) -> str:
    if ctx.metric is not None:
        return "metric"
    if ctx.forward is not None:
        if all(_has_targets(batch) for batch in batches):
            return "metric"
        if ctx.targets is not None or ctx.loss_fn is None:
            raise Skip("timeline needs a metric or a labelled loader; targets describe inputs only")
    if ctx.loss_fn is not None:
        return "loss"
    raise Skip("timeline needs metric, forward with targets, or loss_fn")


def _evaluate(ctx: Context, batches: list[Any], kind: str, notes: list[str]) -> float:
    total, count = 0.0, 0
    for batch in batches:
        size = batch_size(batch)
        if kind == "loss":
            value = float(
                _score(ctx.loss_fn(ctx.model, batch), lambda output, batch: output, notes, batch)
            )
        else:
            if ctx.metric is not None:
                output = call_model(ctx.model, _inputs(batch), ctx.call)
                value = float(_score(output, ctx.metric, notes, batch))
            else:
                # _batches pairs context targets only with context inputs. Loader
                # batches must carry their own labels, checked before measurement.
                output = ctx.forward(_inputs(batch))
                value = float(
                    _score(
                        output,
                        lambda out, batch: out.gather(1, batch[1].long().reshape(-1, 1)),
                        notes,
                        batch,
                    )
                )
        total += value * size
        count += size
    return total / count


def _dead(
    ctx: Context, batches: list[Any], layers: list[str], threshold: float
) -> dict[str, float]:
    live: dict[str, torch.Tensor] = {}
    for batch in batches:
        with capture(ctx.model, layers, to_cpu=True) as seen:
            call_model(ctx.model, _inputs(batch), ctx.call)
        if set(seen) != set(layers):
            raise ValueError("a selected layer did not run")
        for layer, value in seen.items():
            axis = unit_axis(value)
            values = value.float().movedim(axis, 0).flatten(1)
            active = (values.abs() > threshold).any(dim=1)
            live[layer] = active if layer not in live else live[layer] | active
    return {
        f"dead units in layer {layer}": float((~active).sum()) for layer, active in live.items()
    }


def _ablation(
    ctx: Context,
    batches: list[Any],
    layers: list[str],
    units: Sequence[int] | None,
    max_units: int,
    notes: list[str],
) -> dict[str, float]:
    kind = _measurement_kind(ctx, batches)
    baseline = _evaluate(ctx, batches, kind, notes)
    with capture(ctx.model, layers, to_cpu=True) as seen:
        call_model(ctx.model, _inputs(batches[0]), ctx.call)
    if set(seen) != set(layers):
        raise ValueError("a selected layer did not run")
    values = {}
    for layer in layers:
        count = seen[layer].shape[unit_axis(seen[layer])]
        chosen = (
            list(units)[:max_units] if units is not None else list(range(min(count, max_units)))
        )
        for unit in chosen:
            if isinstance(unit, bool) or not isinstance(unit, int) or not 0 <= unit < count:
                raise ValueError("ablation unit is outside the layer's unit axis")

            def edit(value, unit=unit):
                axis = unit_axis(value)
                shape = [1] * value.dim()
                shape[axis] = value.shape[axis]
                mask = torch.ones(value.shape[axis], dtype=torch.float32)
                mask[unit] = 0
                try:
                    return value * mask.reshape(shape).to(value.device, value.dtype)
                except (RuntimeError, NotImplementedError):
                    note = "Ablation ran on the CPU; the device operation was unavailable."
                    if note not in notes:
                        notes.append(note)
                    return (value.cpu() * mask.reshape(shape).to(value.dtype)).to(value.device)

            with intervene(ctx.model, {layer: edit}):
                measured = _evaluate(ctx, batches, kind, notes)
            values[f"{kind} change: unit {unit} of layer {layer}"] = measured - baseline
    return values


def timeline(
    sink: Sink | None,
    ctx: Context,
    analyses: Sequence[str] = ("dead_units",),
    *,
    max_checkpoints: int = 16,
    max_batches: int = 4,
    max_samples: int = 128,
    max_layers: int = 4,
    max_units: int = 4,
    units: Sequence[int] | None = None,
    threshold: float = 1e-8,
    max_seconds: float = 30.0,
) -> dict:
    """Track metric, loss, dead-unit counts and zero-ablation effects over checkpoints.

    When more checkpoints exist than the limit, select evenly through training,
    including the first and last (the last only when the limit is one).
    A time limit is checked between checkpoints, never halfway through one.
    """
    require(ctx, "trajectory")
    ctx = replace(ctx, metric=prepare_metric(ctx.metric)) if ctx.metric is not None else ctx
    chosen = list(dict.fromkeys(analyses))
    if not chosen or any(name not in _CHEAP for name in chosen):
        raise ValueError(f"timeline analyses must be chosen from {', '.join(_CHEAP)}")
    max_checkpoints = _limit(max_checkpoints, "max_checkpoints", 200)
    max_batches = _limit(max_batches, "max_batches")
    max_samples = _limit(max_samples, "max_samples")
    max_layers = _limit(max_layers, "max_layers", 8)
    max_units = _limit(max_units, "max_units", 16)
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("max_seconds must be finite and positive")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    layers = list(dict.fromkeys(ctx.layers))[:max_layers]
    if any(name in chosen for name in ("dead_units", "ablation")) and not layers:
        raise Skip("timeline unit measurements need layers in the analysis context")
    if "loss" in chosen:
        require(ctx, "loss_fn")
    checkpoints = sorted(ctx.trajectory, key=lambda entry: entry[0])
    if len(checkpoints) > max_checkpoints:
        indexes = (
            [len(checkpoints) - 1]
            if max_checkpoints == 1
            else [
                round(i * (len(checkpoints) - 1) / (max_checkpoints - 1))
                for i in range(max_checkpoints)
            ]
        )
        checkpoints = [checkpoints[index] for index in indexes]
    # A checkpoint that is the model's own state would be overwritten by those loaded before it.
    checkpoints = [(step, _unshared(ctx.model, state)) for step, state in checkpoints]
    rows, notes = [], []
    with timer() as clock:
        batches = _batches(ctx, max_batches, max_samples)
        if (
            ctx.metric is not None
            and len(
                {
                    isinstance(batch, (tuple, list)) and len(batch) >= 2 and batch[1] is not None
                    for batch in batches
                }
            )
            > 1
        ):
            notes.append(
                "Mixed target availability: a target-dependent metric may combine different "
                "measures, such as Dice with masks and foreground share without masks. "
                "Do not compare this combined measurement as Dice."
            )
        measured_kind = _measurement_kind(ctx, batches) if "metric" in chosen else None
        original = copy.deepcopy(ctx.model.state_dict())
        started = time.perf_counter()
        stopped = False
        with preserved(ctx.model), torch.no_grad():
            try:
                for step, state in checkpoints:
                    if rows and time.perf_counter() - started >= max_seconds:
                        stopped = True
                        break
                    ctx.model.load_state_dict(state, strict=True)
                    values = {}
                    for analysis in chosen:
                        if analysis in ("loss", "metric"):
                            kind = measured_kind if analysis == "metric" else "loss"
                            values[kind] = _evaluate(ctx, batches, kind, notes)
                        elif analysis == "dead_units":
                            values.update(_dead(ctx, batches, layers, threshold))
                        else:
                            values.update(_ablation(ctx, batches, layers, units, max_units, notes))
                    rows.append((int(step), values))
            finally:
                ctx.model.load_state_dict(original, strict=True)
    labels = list(dict.fromkeys(label for _, values in rows for label in values))
    displayed = labels[:24]
    series = [
        {
            "label": label,
            "x": [step for step, _ in rows],
            "y": [value.get(label) for _, value in rows],
        }
        for label in displayed
    ]
    summary = (
        f"Measured {len(displayed)} quantities at {len(rows)} saved checkpoints using the same "
        f"{sum(batch_size(batch) for batch in batches)} examples."
    )
    if len(rows) < len(ctx.trajectory) or len(layers) < len(ctx.layers) or len(labels) > 24:
        summary += (
            f" Limits applied: {max_checkpoints} checkpoints, {max_layers} layers, "
            f"{max_units} units per layer and 24 displayed quantities."
        )
    if stopped:
        summary += f" Stopped at the {max_seconds:g}-second budget between checkpoints."
    notes.append(
        f"Data is limited to {max_batches} batches and {max_samples} examples; "
        f"unit ablations use at most {max_units} units per layer. "
        "A dead unit never exceeds the absolute activation threshold at any position."
    )
    return blocks.report(
        sink,
        "timeline" + (sink.suffix() if sink else ""),
        "Changes over training",
        summary,
        [
            blocks.curves(series, "training step", "measurement"),
            *(blocks.text(note) for note in notes),
        ],
        params={
            "analyses": chosen,
            "max_checkpoints": max_checkpoints,
            "max_batches": max_batches,
            "max_samples": max_samples,
            "max_layers": max_layers,
            "max_units": max_units,
            "units": list(units) if units is not None else None,
            "threshold": threshold,
            "max_seconds": max_seconds,
        },
        seconds=clock.seconds,
    )


def _run_timeline(ctx: Context, sink: Sink, opts: dict) -> None:
    require(ctx, "trajectory")
    chosen = opts.get("timeline_analyses", ("dead_units",))
    if isinstance(chosen, str):
        chosen = [part.strip() for part in chosen.split(",")]
    options = {
        key: opts[key]
        for key in (
            "max_checkpoints",
            "max_batches",
            "max_samples",
            "max_layers",
            "max_units",
            "units",
            "threshold",
            "max_seconds",
        )
        if key in opts
    }
    timeline(sink, ctx, chosen, **options)


ANALYSES: dict[str, Callable[[Context, Sink, dict], None]] = {"timeline": _run_timeline}
