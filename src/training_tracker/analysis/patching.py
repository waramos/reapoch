"""Measure which internal activations change a model's behaviour.

Patching compares matching clean and corrupted examples. Steering adds the
difference between two groups' mean activations. Scores always mean the user's
metric, averaged over examples; recovery is not clipped to the interval [0, 1].
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from . import (
    Context,
    Sink,
    Skip,
    blocks,
    call_model,
    prepare_metric,
    require,
    timer,
    to_device,
)
from .hooks import capture, first_tensor, intervene, preserved, unit_axis

Metric = Callable[..., torch.Tensor]


def _limit(value: int, name: str, ceiling: int | None = None) -> int:
    value = int(value)
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return min(value, ceiling) if ceiling is not None else value


def _names(layers: Sequence[str], max_layers: int) -> list[str]:
    names = list(dict.fromkeys(layers))[: _limit(max_layers, "max_layers", 32)]
    if not names:
        raise ValueError("at least one layer is required")
    return names


def _batch(inputs: torch.Tensor, device: Any, max_samples: int) -> torch.Tensor:
    if not isinstance(inputs, torch.Tensor) or inputs.dim() < 1 or not len(inputs):
        raise ValueError("inputs must be a nonempty batch tensor")
    return to_device(inputs[: _limit(max_samples, "max_samples")], device)


def _score(output: Any, metric: Metric, notes: list[str], batch: Any = None) -> torch.Tensor:
    try:
        score = metric(output, batch)
    except (RuntimeError, NotImplementedError):
        score = metric(to_device(output, "cpu"), to_device(batch, "cpu"))
        note = "The metric ran on the CPU because its device operation was unavailable."
        if note not in notes:
            notes.append(note)
    if not isinstance(score, torch.Tensor) or not score.numel():
        raise ValueError("metric must return a nonempty tensor")
    # The mean is also a statistic: keep it off devices with limited operators.
    score = score.float().cpu().mean()
    if not math.isfinite(float(score.detach())):
        raise ValueError("metric must be finite")
    return score


def _other_form(output: Any, scored: float, metric: Any, batch: Any) -> bool:
    """Whether the metric gives another value for this output once it has no gradient.

    Only a remark depends on the answer, so an output that cannot be rebuilt without its
    graph (a container this module does not know) counts as no difference found.
    """
    try:
        with torch.no_grad():
            plain = float(_score(_detached(output), metric, [], batch))
    except Exception:  # noqa: BLE001
        return False
    return abs(plain - scored) > 1e-6


def _detached(output: Any) -> Any:
    """The same output with every tensor cut from the graph."""
    if isinstance(output, torch.Tensor):
        return output.detach()
    if isinstance(output, Mapping):
        values = {key: _detached(value) for key, value in output.items()}
        return values if type(output) is dict else type(output)(values)
    if isinstance(output, (list, tuple)):
        items = [_detached(value) for value in output]
        # A named tuple takes its fields one by one.
        return type(output)(*items) if hasattr(output, "_fields") else type(output)(items)
    return output


def _selection(values: Any, layer: str) -> Any:
    return values.get(layer) if isinstance(values, Mapping) else values


def _patches(
    seen: dict[str, torch.Tensor], units: Any, positions: Any, max_units: int, max_patches: int
) -> tuple[list[tuple[str, int | None, Any]], bool]:
    chosen, capped = [], False
    for layer, activation in seen.items():
        selected = _selection(units, layer)
        unit_values = list(dict.fromkeys(selected)) if selected is not None else [None]
        capped |= len(unit_values) > max_units
        position_values = _selection(positions, layer)
        position_values = list(position_values) if position_values is not None else [None]
        for unit in unit_values[:max_units]:
            for position in position_values:
                _index(activation, unit, position)
                if len(chosen) >= max_patches:
                    return chosen, True
                chosen.append((layer, unit, position))
    if not chosen:
        raise ValueError("no patches selected")
    return chosen, capped


def _index(activation: torch.Tensor, unit: int | None, position: Any) -> tuple[Any, ...]:
    axis = unit_axis(activation)
    index: list[Any] = [slice(None)] * activation.dim()
    if unit is not None:
        if (
            isinstance(unit, bool)
            or not isinstance(unit, int)
            or not 0 <= unit < activation.shape[axis]
        ):
            raise ValueError("unit is outside the layer's unit axis")
        index[axis] = unit
    if position is not None:
        axes = [i for i in range(1, activation.dim()) if i != axis]
        coords = (position,) if isinstance(position, int) else tuple(position)
        if not axes or len(coords) != len(axes):
            raise ValueError("position must give one index for each spatial or sequence axis")
        for dim, coordinate in zip(axes, coords, strict=True):
            if not isinstance(coordinate, int) or not 0 <= coordinate < activation.shape[dim]:
                raise ValueError("position is outside the layer output")
            index[dim] = coordinate
    return tuple(index)


def _replacement(
    value: torch.Tensor, clean: torch.Tensor, unit: int | None, position: Any, notes: list[str]
) -> torch.Tensor:
    if value.shape != clean.shape:
        raise ValueError("clean and corrupted layer outputs must have matching shapes")
    if unit is None and position is None:
        # Downstream in-place operations must not rewrite the stored clean activation.
        return clean.to(value.device, value.dtype).clone()
    mask = torch.zeros(value.shape, dtype=torch.bool, device="cpu")
    mask[_index(value, unit, position)] = True
    try:
        return torch.where(mask.to(value.device), clean.to(value.device, value.dtype), value)
    except (RuntimeError, NotImplementedError):
        note = "Activation replacement ran on the CPU because its device operation was unavailable."
        if note not in notes:
            notes.append(note)
        return torch.where(mask, clean.cpu().to(value.dtype), value.cpu()).to(value.device)


def _label(layer: str, unit: int | None, position: Any) -> str:
    label = f"layer {layer}" if unit is None else f"unit {unit} of layer {layer}"
    return label if position is None else f"{label}, position {position}"


def _recovery(value: float, clean: float, corrupted: float) -> float | None:
    gap = clean - corrupted
    tolerance = 1e-5 * max(abs(clean), abs(corrupted), 1e-30)
    return (value - corrupted) / gap if abs(gap) > tolerance else None


def _result(
    sink: Sink | None,
    name: str,
    title: str,
    rows: list[list[Any]],
    clean: float,
    corrupted: float,
    params: dict,
    notes: list[str],
    seconds: float,
    extra: list[dict] | None = None,
) -> dict:
    recoveries = [row[-1] for row in rows if row[-1] is not None]
    headline = (
        f"The largest recovery was {max(recoveries):.1%} of the clean-to-corrupted difference."
        if recoveries
        else "Recovery is undefined because the clean and corrupted metrics differ by less "
        "than rounding error."
    )
    summary = f"Measured {len(rows)} changes to internal activations. {headline}"
    if params.get("capped"):
        summary += (
            f" Limits applied: {params['max_samples']} examples, {params['max_layers']} layers,"
            f" {params['max_units']} units per layer and {params['max_patches']} patches."
        )
    if (
        name == "activation-patching"
        and params.get("units") is None
        and params.get("positions") is None
    ):
        if rows and len(recoveries) == len(rows) and all(value >= 0.999 for value in recoveries):
            notes.append(
                "Every whole-layer patch restored the output. In a sequential model, "
                "whole-layer patching always restores the downstream output. Use per-unit "
                "or per-position patching to localise the effect."
            )
    unreliable = [
        row[0]
        for block in extra or []
        if block.get("type") == "table"
        for row in block["rows"]
        if row[3] > 0.25
    ]
    if unreliable:
        summary += " Linear estimate unreliable here: " + ", ".join(unreliable) + "."
    contents = [
        blocks.tiles(
            [
                {"label": "clean metric", "value": clean},
                {"label": "corrupted metric", "value": corrupted},
            ]
        ),
        blocks.table(["patch", "metric", "recovery"], rows),
        *(extra or []),
        *(blocks.text(note) for note in notes),
    ]
    return blocks.report(
        sink,
        name + (sink.suffix() if sink else ""),
        title,
        summary,
        contents,
        params=params,
        seconds=seconds,
    )


def activation_patching(
    sink: Sink | None,
    model: torch.nn.Module,
    clean_inputs: torch.Tensor,
    corrupted_inputs: torch.Tensor,
    layers: Sequence[str],
    metric: Metric,
    *,
    device: Any = "cpu",
    units: Any = None,
    positions: Any = None,
    max_samples: int = 32,
    max_layers: int = 16,
    max_units: int = 8,
    max_patches: int = 64,
    forward: Callable | None = None,
    targets: torch.Tensor | None = None,
) -> dict:
    """Restore clean activations in corrupted examples, one patch at a time.

    `units` and `positions` are lists, or maps from layer names to lists.
    Positions are token indices for (N,T,D), or spatial tuples for (N,C,H,W).
    When both are given, every selected unit/position pair is patched separately.
    """
    metric = prepare_metric(metric)
    names = _names(layers, max_layers)
    max_units = _limit(max_units, "max_units", 400)
    max_patches = _limit(max_patches, "max_patches", 400)
    if clean_inputs.shape != corrupted_inputs.shape:
        raise ValueError("clean and corrupted inputs must have matching shapes")
    clean = _batch(clean_inputs, device, max_samples)
    corrupted = _batch(corrupted_inputs, device, max_samples)
    call, notes = forward or model, []
    targets = to_device(targets[: len(clean)] if targets is not None else None, device)
    # Corruption and patched mixtures are judged against the clean examples' targets.
    with timer() as clock, preserved(model), torch.no_grad():
        with capture(model, names, to_cpu=True) as seen:
            clean_score = float(_score(call(clean), metric, notes, (clean, targets)))
        if set(seen) != set(names):
            raise ValueError("a selected layer did not run on the clean inputs")
        corrupted_score = float(_score(call(corrupted), metric, notes, (corrupted, targets)))
        patches, capped = _patches(seen, units, positions, max_units, max_patches)
        rows = []
        for layer, unit, position in patches:

            def edit(value, layer=layer, unit=unit, position=position):
                return _replacement(value, seen[layer], unit, position, notes)

            with intervene(model, {layer: edit}):
                value = float(_score(call(corrupted), metric, notes, (corrupted, targets)))
            rows.append(
                [
                    _label(layer, unit, position),
                    value,
                    _recovery(value, clean_score, corrupted_score),
                ]
            )
    params = {
        "layers": names,
        "units": units,
        "positions": positions,
        "max_samples": max_samples,
        "max_layers": min(max_layers, 32),
        "max_units": max_units,
        "max_patches": max_patches,
        "capped": capped or len(clean_inputs) > max_samples or len(layers) > len(names),
    }
    return _result(
        sink,
        "activation-patching",
        "Restoring clean activations",
        rows,
        clean_score,
        corrupted_score,
        params,
        notes,
        clock.seconds,
    )


def attribution_patching(
    sink: Sink | None,
    model: torch.nn.Module,
    clean_inputs: torch.Tensor,
    corrupted_inputs: torch.Tensor,
    layers: Sequence[str],
    metric: Metric,
    *,
    device: Any = "cpu",
    units: Any = None,
    positions: Any = None,
    max_samples: int = 32,
    max_layers: int = 16,
    max_units: int = 8,
    max_patches: int = 64,
    real_patching: dict | None = None,
    forward: Callable | None = None,
    targets: torch.Tensor | None = None,
) -> dict:
    """Approximate patch effects using two forwards and one gradient evaluation.

    The gradient at corrupted activations is multiplied by the clean minus
    corrupted change. `real_patching` may be an activation_patching report;
    matching patches then include a comparison without additional forward passes.
    """
    metric = prepare_metric(metric)
    names = _names(layers, max_layers)
    max_units = _limit(max_units, "max_units", 400)
    max_patches = _limit(max_patches, "max_patches", 400)
    if clean_inputs.shape != corrupted_inputs.shape:
        raise ValueError("clean and corrupted inputs must have matching shapes")
    clean = _batch(clean_inputs, device, max_samples).detach().clone()
    corrupted = _batch(corrupted_inputs, device, max_samples).detach().clone()
    # Both ends alike, so a metric that asks whether its output has a gradient gets the
    # same answer for each, even through a model with no trainable weights.
    for end in (clean, corrupted):
        if end.is_floating_point():
            end.requires_grad_(True)
    call, notes = forward or model, []
    targets = to_device(targets[: len(clean)] if targets is not None else None, device)
    # Corruption and patched mixtures are judged against the clean examples' targets.
    with timer() as clock, preserved(model), torch.enable_grad():
        # This also supports entirely frozen models without accumulating parameter gradients.
        for parameter in model.parameters():
            if parameter.is_floating_point():
                parameter.requires_grad_(True)
        # The clean end is scored with gradients on, as the corrupted end must be. A metric
        # may take a differentiable form when its output has a gradient (Dice on the
        # probabilities, not on the thresholded mask): scored without one, the two ends
        # would be two measures, and identical inputs would show a gap.
        with capture(model, names, to_cpu=True) as clean_seen:
            clean_output = call(clean)
            clean_score = float(_score(clean_output, metric, notes, (clean, targets)).detach())
            two_forms = _other_form(clean_output, clean_score, metric, (clean, targets))
            del clean_output
        with capture(model, names, detach=False) as seen:
            corrupted_output = call(corrupted)
            score = _score(corrupted_output, metric, notes, (corrupted, targets))
        # An end whose output is saturated can hide the difference; the other may show it.
        if two_forms or _other_form(
            corrupted_output, float(score.detach()), metric, (corrupted, targets)
        ):
            notes.append(
                "The metric takes a differentiable form where a gradient is needed. Both ends "
                "of this estimate use that form, so its scores are not those of activation "
                "patching, which uses the metric as it is."
            )
        del corrupted_output
        if set(seen) != set(names) or set(clean_seen) != set(names):
            raise ValueError("a selected layer did not run on both input batches")
        corrupted_score = float(score.detach())
        active = [name for name in names if seen[name].requires_grad]
        if not score.requires_grad:
            raise Skip("the chosen metric has no gradient; use activation patching instead")
        gradients = (
            torch.autograd.grad(score, [seen[name] for name in active], allow_unused=True)
            if active
            else []
        )
        gradient_by_name = dict(zip(active, gradients, strict=True))
        patches, capped = _patches(clean_seen, units, positions, max_units, max_patches)
        effects = {}
        for name in names:
            gradient = gradient_by_name.get(name)
            delta = clean_seen[name].float() - seen[name].detach().float().cpu()
            effects[name] = (
                delta * gradient.detach().float().cpu()
                if gradient is not None
                else torch.zeros_like(delta)
            )
        rows = []
        for layer, unit, position in patches:
            effect = float(effects[layer][_index(effects[layer], unit, position)].double().sum())
            value = corrupted_score + effect
            rows.append(
                [
                    _label(layer, unit, position),
                    value,
                    _recovery(value, clean_score, corrupted_score),
                ]
            )
    comparison = []
    if real_patching is not None:
        actual = {}
        for block in real_patching.get("blocks", []):
            if block.get("type") == "table" and block.get("columns") == [
                "patch",
                "metric",
                "recovery",
            ]:
                actual.update({row[0]: row[2] for row in block["rows"]})
        matched = [
            [
                label,
                estimate,
                actual[label],
                abs(estimate - actual[label]),
                "linear estimate unreliable here" if abs(estimate - actual[label]) > 0.25 else "",
            ]
            for label, _, estimate in rows
            if label in actual and actual[label] is not None and estimate is not None
        ]
        if matched:
            comparison = [
                blocks.table(
                    ["patch", "estimated recovery", "actual recovery", "absolute error", "note"],
                    matched,
                ),
                blocks.tiles(
                    [
                        {
                            "label": "mean absolute recovery error",
                            "value": sum(row[3] for row in matched) / len(matched),
                        }
                    ]
                ),
            ]
        else:
            notes.append(
                "No matching real patches with defined recovery were available to compare."
            )
    else:
        notes.append(
            "This is a first-order estimate; no real patching results were supplied to compare."
        )
    params = {
        "layers": names,
        "units": units,
        "positions": positions,
        "max_samples": max_samples,
        "max_layers": min(max_layers, 32),
        "max_units": max_units,
        "max_patches": max_patches,
        "capped": capped or len(clean_inputs) > max_samples or len(layers) > len(names),
        "compared_real_patching": real_patching is not None,
    }
    return _result(
        sink,
        "attribution-patching",
        "Estimating activation changes with gradients",
        rows,
        clean_score,
        corrupted_score,
        params,
        notes,
        clock.seconds,
        comparison,
    )


def _images(output: Any, render: Callable | None) -> torch.Tensor | None:
    value = render(output) if render else first_tensor(output)
    if not isinstance(value, torch.Tensor):
        return None
    value = value.detach().float().cpu()
    if render is None and value.dim() == 4 and value.shape[1] in (1, 3):
        value = value[:, 0] if value.shape[1] == 1 else value.permute(0, 2, 3, 1)
    if value.dim() == 3 or value.dim() == 4 and value.shape[-1] == 3:
        return value.clamp(0, 1)
    return None


def steering(
    sink: Sink | None,
    model: torch.nn.Module,
    inputs: torch.Tensor,
    positive_inputs: torch.Tensor,
    negative_inputs: torch.Tensor,
    layer: str,
    metric: Metric,
    *,
    device: Any = "cpu",
    strengths: Sequence[float] = (-2, -1, 0, 1, 2),
    max_samples: int = 32,
    max_strengths: int = 9,
    max_images: int = 4,
    render: Callable | None = None,
    forward: Callable | None = None,
    group_forward: Callable | None = None,
    targets: torch.Tensor | None = None,
    positive_label: str = "positive_inputs",
    negative_label: str = "negative_inputs",
) -> dict:
    """Add a group difference in activation to each example, at several strengths.

    Only the example axis is averaged. Sequence and spatial positions therefore
    need the same shape in the positive, negative and evaluated activations.
    """
    metric = prepare_metric(metric)
    max_strengths = _limit(max_strengths, "max_strengths", 32)
    max_images = _limit(max_images, "max_images", 12)
    selected = [float(value) for value in strengths[:max_strengths]]
    if not selected or any(not math.isfinite(value) for value in selected):
        raise ValueError("strengths must be a nonempty sequence of finite numbers")
    inputs = _batch(inputs, device, max_samples)
    targets = to_device(targets[: len(inputs)] if targets is not None else None, device)
    positive = _batch(positive_inputs, device, max_samples)
    negative = _batch(negative_inputs, device, max_samples)
    notes, images, groups, values = [], {}, [], []
    call = forward or model
    with timer() as clock, preserved(model), torch.no_grad():
        means = []
        # The two groups are run for what the layer does with them. `forward` may be a
        # loss that pairs its inputs with the targets of `inputs`, which are other examples.
        gather = group_forward or call
        for group in (positive, negative):
            with capture(model, [layer], to_cpu=True) as seen:
                gather(group)
            if layer not in seen:
                raise ValueError("the selected layer did not run")
            means.append(seen[layer].float().mean(dim=0, keepdim=True))
        if means[0].shape != means[1].shape:
            raise ValueError(
                "positive and negative activations must have matching non-batch shapes"
            )
        direction = means[0] - means[1]
        baseline = float(_score(call(inputs), metric, notes, (inputs, targets)))
        for strength_index, strength in enumerate(selected):

            def edit(value, strength=strength):
                if value.shape[1:] != direction.shape[1:]:
                    raise ValueError(
                        "steered activations must match the direction's non-batch shape"
                    )
                try:
                    return value + strength * direction.to(value.device, value.dtype)
                except (RuntimeError, NotImplementedError):
                    note = "Steering addition ran on the CPU; the device operation was unavailable."
                    if note not in notes:
                        notes.append(note)
                    return (value.cpu() + strength * direction.to(value.dtype)).to(value.device)

            with intervene(model, {layer: edit}):
                output = call(inputs)
            values.append(float(_score(output, metric, notes, (inputs, targets))))
            shown = _images(output, render)
            if shown is not None:
                items = []
                for image_index, image in enumerate(shown[:max_images]):
                    key = f"strength-{strength_index}-example-{image_index}"
                    images[key] = image
                    items.append({"image_key": key, "caption": f"example {image_index}"})
                groups.append({"title": f"strength {strength:g}", "items": items})
        direction_norm = float(direction.double().norm())
    if not groups:
        notes.append("The outputs are not images; provide a render function to show a gallery.")
    capped = (
        len(strengths) > max_strengths
        or len(positive_inputs) > max_samples
        or len(negative_inputs) > max_samples
        or len(inputs) >= max_samples
    )
    summary = (
        f"Added the mean activation of {positive_label} minus {negative_label} "
        f"to layer {layer} at {len(selected)} strengths. "
        f"The metric ranged from {min(values):.4g} to {max(values):.4g}, "
        f"compared with {baseline:.4g} unchanged."
    )
    if capped:
        summary += (
            f" Limits applied: {max_samples} examples per group and {max_strengths} strengths."
        )
    contents = [
        blocks.tiles(
            [
                {"label": "unchanged metric", "value": baseline},
                {"label": "direction length", "value": direction_norm},
            ]
        ),
        blocks.curves([{"label": "metric", "x": selected, "y": values}], "strength", "metric"),
        blocks.table(
            ["strength", "metric", "change"],
            [
                [strength, value, value - baseline]
                for strength, value in zip(selected, values, strict=True)
            ],
        ),
        *([blocks.gallery(groups, "Outputs across steering strengths")] if groups else []),
        *(blocks.text(note) for note in notes),
    ]
    return blocks.report(
        sink,
        "steering" + (sink.suffix() if sink else ""),
        f"Steering layer {layer}",
        summary,
        contents,
        params={
            "layer": layer,
            "strengths": selected,
            "max_samples": max_samples,
            "max_strengths": max_strengths,
            "max_images": max_images,
            "positive_label": positive_label,
            "negative_label": negative_label,
            "positive_samples": len(positive),
            "negative_samples": len(negative),
        },
        images=images,
        seconds=clock.seconds,
    )


def _context_call(ctx: Context) -> tuple[Callable, Metric]:
    if ctx.metric is not None:
        if ctx.call is None:
            return ctx.model, ctx.metric
        # A model that is not called with one positional input comes with an adapter, and
        # the other analyses use it. Without it here the model was called the plain way.
        return (lambda inputs: call_model(ctx.model, inputs, ctx.call)), ctx.metric
    if ctx.forward is not None and ctx.targets is not None:

        def metric(output):
            values = first_tensor(output)
            targets = ctx.targets[: len(values)].to(values.device)
            return values.gather(1, targets.long().reshape(-1, 1)).squeeze(1)

        return ctx.forward, metric
    if ctx.loss_fn is not None:

        def call(inputs):
            targets = ctx.targets if ctx.targets is not None else ctx.intervention_targets
            batch = (
                inputs
                if targets is None
                else (inputs, to_device(targets[: len(inputs)], ctx.device))
            )
            return ctx.loss_fn(ctx.model, batch)

        return call, lambda output: output
    raise Skip("needs metric, forward with targets, or loss_fn in the analysis context")


def _group_call(ctx: Context, call: Callable) -> Callable:
    """What steering runs its two groups through.

    The call the scores use, unless that call is the loss: a loss pairs its inputs with
    the targets of `inputs`, which are other examples than a group's. Then the model is
    called on the group alone, through the context's own forward or adapter where it has one.
    """
    judged_by_loss = ctx.metric is None and (ctx.forward is None or ctx.targets is None)
    if not judged_by_loss:
        return call
    if ctx.forward is not None:
        return ctx.forward
    if ctx.call is not None:
        return lambda inputs: call_model(ctx.model, inputs, ctx.call)
    return ctx.model


def _required_inputs(ctx: Context, *names: str) -> None:
    # Tensor equality is not a scalar truth value, so require() cannot test these fields.
    missing = [name for name in names if getattr(ctx, name) is None]
    if missing:
        raise Skip(f"needs {', '.join(missing)} in the analysis context")


def _patch_options(opts: dict) -> dict:
    return {
        key: opts[key]
        for key in ("units", "positions", "max_samples", "max_layers", "max_units", "max_patches")
        if key in opts
    }


def _run_activation(ctx: Context, sink: Sink, opts: dict) -> None:
    require(ctx, "layers")
    _required_inputs(ctx, "clean_inputs", "corrupted_inputs")
    call, metric = _context_call(ctx)
    result = activation_patching(
        sink,
        ctx.model,
        to_device(ctx.clean_inputs, ctx.device),
        to_device(ctx.corrupted_inputs, ctx.device),
        ctx.layers,
        metric,
        device=ctx.device,
        forward=call,
        targets=ctx.targets,
        **_patch_options(opts),
    )
    # Results stay in memory for the adjacent approximation entry; no inputs are saved here.
    ctx.extra["activation_patching_result"] = result


def _run_attribution(ctx: Context, sink: Sink, opts: dict) -> None:
    require(ctx, "layers")
    _required_inputs(ctx, "clean_inputs", "corrupted_inputs")
    call, metric = _context_call(ctx)
    attribution_patching(
        sink,
        ctx.model,
        to_device(ctx.clean_inputs, ctx.device),
        to_device(ctx.corrupted_inputs, ctx.device),
        ctx.layers,
        metric,
        device=ctx.device,
        forward=call,
        targets=ctx.targets,
        real_patching=ctx.extra.get("activation_patching_result"),
        **_patch_options(opts),
    )


def _run_steering(ctx: Context, sink: Sink, opts: dict) -> None:
    require(ctx, "layers")
    _required_inputs(ctx, "inputs", "positive_inputs", "negative_inputs")
    call, metric = _context_call(ctx)
    options = {
        key: opts[key]
        for key in ("strengths", "max_samples", "max_strengths", "max_images")
        if key in opts
    }
    for key in ("positive_label", "negative_label"):
        if key in opts or key in ctx.extra:
            options[key] = opts.get(key, ctx.extra.get(key))
    steering(
        sink,
        ctx.model,
        to_device(ctx.inputs, ctx.device),
        to_device(ctx.positive_inputs, ctx.device),
        to_device(ctx.negative_inputs, ctx.device),
        opts.get("layer", ctx.layers[0]),
        metric,
        device=ctx.device,
        render=ctx.render,
        forward=call,
        group_forward=_group_call(ctx, call),
        targets=ctx.targets,
        **options,
    )


ANALYSES: dict[str, Callable[[Context, Sink, dict], None]] = {
    "activation_patching": _run_activation,
    "attribution_patching": _run_attribution,
    "steering": _run_steering,
}
