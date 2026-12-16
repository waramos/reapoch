"""Examples, input gradients and interventions for individual hidden units."""

from __future__ import annotations

import copy
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import torch

from . import Context, Sink, Skip, batch_size, call_model, prepare_metric, require, timer, to_device
from . import blocks as b
from .hooks import capture, expand_units, intervene, preserved, unit_activations, unit_count


def _name(kind: str, layer: str, sink: Sink | None) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]", "-", layer)[:48] or "root"
    return f"{kind}-{slug}{sink.suffix() if sink is not None else ''}"


def _inputs(batch: Any) -> Any:
    return batch[0] if isinstance(batch, (tuple, list)) else batch


def _slice(batch: Any, count: int) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch[:count]
    if isinstance(batch, Mapping):
        return {key: _slice(value, count) for key, value in batch.items()}
    if isinstance(batch, (tuple, list)):
        return type(batch)(_slice(value, count) for value in batch)
    return batch


def _batches(loader: Iterable, max_batches: int, max_samples: int) -> tuple[list, bool]:
    if max_batches < 1 or max_samples < 1:
        raise ValueError("max_batches and max_samples must be positive")
    batches, count = [], 0
    for index, batch in enumerate(loader):
        if index >= max_batches or count >= max_samples:
            break
        batch = to_device(_slice(batch, max_samples - count), "cpu")
        count += batch_size(batch)
        if batch_size(batch):
            batches.append(batch)
    if not batches:
        raise ValueError("the loader yielded no examples")
    return batches, len(batches) >= max_batches or count >= max_samples


def _ranges(indices: Sequence[int], limit: int = 1200) -> str:
    ranges = []
    for index in indices:
        if ranges and index == ranges[-1][1] + 1:
            ranges[-1][1] = index
        else:
            ranges.append([index, index])
    result = ", ".join(str(a) if a == z else f"{a}–{z}" for a, z in ranges)
    if len(result) > limit:
        result = result[:limit].rsplit(", ", 1)[0] + ", …"
    return result or "none"


def _chosen(
    units: Sequence[int] | None, activity: torch.Tensor, max_units: int, samples: int = 0
) -> tuple[list[int], bool, str]:
    """Units to analyse and a sentence saying how they were chosen.

    Activity is measured on the examples at hand only, so the note says how
    many; a unit idle on a few examples is not necessarily dead.
    """
    if max_units < 1 or max_units > 200:
        raise ValueError("max_units must be between 1 and 200")
    dead = int((activity == 0).sum())
    where = f" on these {samples} examples" if samples else " on the analysis inputs"
    if units is None:
        order = activity.argsort(descending=True, stable=True)
        values = order[activity[order] > 0].tolist()
        count = min(len(values), max_units)
        picked = "the most active unit" if count == 1 else f"the {count} most active units"
        note = f" Chose {picked}" + (
            f"; skipped {dead} that were inactive{where}." if dead else "."
        )
        if not values:
            note = ""
    else:
        values = list(dict.fromkeys(units))
        if not values or any(not isinstance(i, int) or not 0 <= i < len(activity) for i in values):
            raise ValueError("units must be nonempty and within the layer's unit dimension")
        inactive = [i for i in values[:max_units] if activity[i] == 0]
        note = f" Requested units inactive{where}: {_ranges(inactive)}." if inactive else ""
    if dead == len(activity):
        note += f" Every unit in this layer was inactive{where}."
    return values[:max_units], len(values) > max_units, note


def _inactive_report(sink, kind, layer, note):
    return b.report(
        sink,
        _name(kind, layer, sink),
        f"Inactive layer: {layer}",
        note.strip(),
        [b.text(note.strip())],
        params={"layer": layer, "units": []},
    )


def _images(inputs: Any, render: Callable | None = None) -> torch.Tensor | None:
    images = render(inputs) if render is not None else inputs
    if not isinstance(images, torch.Tensor):
        return None
    images = images.detach().float().cpu()
    if render is None and images.dim() == 4 and images.shape[1] in (1, 3):
        images = images[:, 0] if images.shape[1] == 1 else images.permute(0, 2, 3, 1)
    if images.dim() == 3 or (images.dim() == 4 and images.shape[-1] == 3):
        return images.clamp(0, 1)
    return None


def _collect_all(model, batches, layers, device, call=None) -> dict[str, dict[str, torch.Tensor]]:
    """What the batches do to each layer, in one pass of the model.

    For each layer that ran: `mean` and `max`, every example's activation of every unit
    reduced over positions; `abs_max`, the largest magnitude; and `activity`, each unit's
    mean magnitude over the examples.
    """
    parts: dict[str, dict[str, list[torch.Tensor]]] = {}
    with preserved(model), torch.no_grad(), capture(model, layers, to_cpu=True) as seen:
        for batch in batches:
            seen.clear()
            call_model(model, to_device(_inputs(batch), device), call)
            for layer, output in seen.items():
                found = parts.setdefault(layer, {"mean": [], "max": [], "abs_max": [], "sum": []})
                magnitude = output.float().abs()
                found["mean"].append(unit_activations(output, "mean").float())
                found["max"].append(unit_activations(output, "max").float())
                found["abs_max"].append(unit_activations(magnitude, "max"))
                found["sum"].append(unit_activations(magnitude).mean(dim=0) * output.shape[0])
    stats = {}
    for layer, found in parts.items():
        count = sum(len(x) for x in found["mean"])
        if count:
            stats[layer] = {key: torch.cat(found[key]) for key in ("mean", "max", "abs_max")}
            stats[layer]["activity"] = torch.stack(found["sum"]).sum(dim=0) / count
    return stats


def collect(
    model: torch.nn.Module,
    loader: Iterable,
    layers: Sequence[str],
    device: Any = "cpu",
    max_batches: int = 4,
    max_samples: int = 256,
    call: Callable | None = None,
) -> dict:
    """One pass over the data for several layers, to hand to `top_examples`, `dead_units`
    and `ablation` as `shared`, so that they do not each run the model again."""
    batches, capped = _batches(loader, max_batches, max_samples)
    return {
        "batches": batches,
        "capped": capped,
        "max_batches": max_batches,
        "max_samples": max_samples,
        "stats": _collect_all(model, batches, list(layers), device, call=call),
    }


def _data(shared, loader, max_batches, max_samples):  # noqa: ANN202
    """The batches and limits to work with: those of a shared pass when there is one."""
    if shared is None:
        return (*_batches(loader, max_batches, max_samples), max_batches, max_samples)
    return shared["batches"], shared["capped"], shared["max_batches"], shared["max_samples"]


def _collect(model, batches, layer, device, reduce="mean", shared=None, call=None):
    stats = (
        shared["stats"]
        if shared is not None
        else _collect_all(model, batches, [layer], device, call=call)
    )
    if layer not in stats:
        if shared is None and not sum(batch_size(batch) for batch in batches):
            raise ValueError("the analysis inputs contain no examples")
        raise ValueError("the selected layer did not run")
    return stats[layer][reduce], stats[layer]["activity"]


def _limit_note(hit: bool, max_batches: int, max_samples: int, max_units: int) -> str:
    return (
        f" Limits: {max_batches} batches, {max_samples} examples and {max_units} units."
        if hit
        else ""
    )


def top_examples(
    sink: Sink | None,
    model: torch.nn.Module,
    loader: Iterable,
    layer: str,
    device: Any = "cpu",
    units: Sequence[int] | None = None,
    top_k: int = 5,
    max_batches: int = 4,
    max_samples: int = 256,
    max_units: int = 8,
    reduce: str = "mean",
    render: Callable | None = None,
    shared: dict | None = None,
    call: Callable | None = None,
) -> dict:
    """Rank examples by a unit's mean (or maximum) activation across positions.

    `shared` is what `collect` returned for these layers; its data and limits are then used.
    """
    if not 1 <= top_k <= 50 or top_k * max_units > 400:
        raise ValueError("top_k must be 1 to 50 and top_k * max_units at most 400")
    if reduce not in ("mean", "max"):
        raise ValueError("reduce must be 'mean' or 'max'")
    with timer() as clock:
        batches, capped, max_batches, max_samples = _data(shared, loader, max_batches, max_samples)
        values, activity = _collect(model, batches, layer, device, reduce, shared, call=call)
        selected, unit_cap, selection_note = _chosen(units, activity, max_units, values.shape[0])
        if not activity.any():
            return _inactive_report(sink, "top-examples", layer, selection_note)
        rendered = [_images(_inputs(batch), render) for batch in batches]
        view = torch.cat(rendered) if all(image is not None for image in rendered) else None
        rows, groups, images = [], [], {}
        for unit in selected:
            order = torch.argsort(values[:, unit], descending=True, stable=True)[:top_k].tolist()
            title = f"unit {unit} of layer {layer}"
            items = []
            for rank, index in enumerate(order):
                score = float(values[index, unit])
                rows.append([title, rank + 1, index, score])
                if view is not None:
                    key = f"unit-{unit}-example-{index}"
                    images[key] = view[index]
                    items.append({"image_key": key, "caption": f"example {index}: {score:.4g}"})
            if items:
                groups.append({"title": title, "items": items})
        blocks = [b.table(["Unit", "Rank", "Example index", "Activation"], rows)]
        blocks.append(b.gallery(groups) if groups else b.text("Inputs cannot be shown as images."))
    return b.report(
        sink,
        _name("top-examples", layer, sink),
        f"Top examples: {layer}",
        f"Ranked {values.shape[0]} examples for {len(selected)} units by {reduce} activation."
        + selection_note
        + _limit_note(capped or unit_cap, max_batches, max_samples, max_units),
        blocks,
        params={
            "layer": layer,
            "units": selected,
            "top_k": top_k,
            "max_batches": max_batches,
            "max_samples": max_samples,
            "max_units": max_units,
            "reduce": reduce,
        },
        images=images,
        seconds=clock.seconds,
    )


def dead_units(
    sink: Sink | None,
    model: torch.nn.Module,
    loader: Iterable,
    layer: str,
    device: Any = "cpu",
    threshold: float = 1e-8,
    max_batches: int = 4,
    max_samples: int = 512,
    max_units: int = 200,
    shared: dict | None = None,
    call: Callable | None = None,
) -> dict:
    """Count every unit; `max_units` only caps the displayed least-active units.

    `shared` is what `collect` returned for these layers; its data and limits are then used.
    """
    if threshold < 0:
        raise ValueError("threshold must be nonnegative")
    if max_units < 1:
        raise ValueError("max_units must be positive")
    display_limit = min(max_units, 50)
    with timer() as clock:
        batches, capped, max_batches, max_samples = _data(shared, loader, max_batches, max_samples)
        stats = (
            shared["stats"] if shared else _collect_all(model, batches, [layer], device, call=call)
        )
        if layer not in stats:
            raise ValueError("the selected layer did not run")
        active = stats[layer]["abs_max"] > threshold
        counts, samples = active.sum(dim=0), active.shape[0]
        frequencies = counts.float() / samples
        dead = int((counts == 0).sum())
        count = len(counts)
        order = frequencies.argsort(stable=True)
        ranked = frequencies[order]
        selected = order[(ranked > 0) & (ranked < 1)][:display_limit].tolist()
        dead_indices = (counts == 0).nonzero().flatten().tolist()
    return b.report(
        sink,
        _name("dead-units", layer, sink),
        f"Inactive units: {layer}",
        f"{dead} of {count} units never activated across {samples} examples."
        + (f" Data limited to {max_batches} batches and {max_samples} examples." if capped else "")
        + (f" Showing the {len(selected)} least-active living units." if selected else ""),
        [
            b.tiles(
                [
                    {"label": "Dead units", "value": dead},
                    {"label": "Total units", "value": count},
                    {"label": "Examples", "value": samples},
                ]
            ),
            b.text(f"{dead} dead units: {_ranges(dead_indices)}."),
            *(
                [
                    b.bars(
                        [
                            {
                                "label": f"unit {unit} of layer {layer}",
                                "value": float(frequencies[unit]),
                            }
                            for unit in selected
                        ],
                        value_label="Fraction of examples with nonzero activation",
                        max=1.0,
                    )
                ]
                if selected
                else []
            ),
        ],
        params={
            "layer": layer,
            "threshold": threshold,
            "max_batches": max_batches,
            "max_samples": max_samples,
            "max_units": max_units,
            "displayed_units": selected,
        },
        seconds=clock.seconds,
    )


def _score(model, batches, device, loss_fn=None, metric=None, call=None):
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in batches:
            batch = to_device(batch, device)
            value = (
                metric(call_model(model, _inputs(batch), call), batch)
                if metric is not None
                else loss_fn(model, batch)
            )
            size = batch_size(batch)
            total += float(torch.as_tensor(value).detach().float().cpu().mean()) * size
            count += size
    return total / count


def ablation(
    sink: Sink | None,
    model: torch.nn.Module,
    loader: Iterable,
    layer: str,
    device: Any = "cpu",
    loss_fn: Callable | None = None,
    metric: Callable | None = None,
    units: Sequence[int] | None = None,
    mode: str = "zero",
    whole_layer: bool = False,
    max_batches: int = 4,
    max_samples: int = 256,
    max_units: int = 16,
    shared: dict | None = None,
    call: Callable | None = None,
) -> dict:
    """Replace one unit at a time (or a whole layer) by zero or its dataset mean.

    `shared` is what `collect` returned for these layers; its data and limits are then used.
    """
    metric = prepare_metric(metric) if metric is not None else None
    if mode not in ("zero", "mean"):
        raise ValueError("mode must be zero or mean")
    if loss_fn is None and metric is None:
        raise ValueError("ablation needs loss_fn or metric")
    with timer() as clock:
        batches, capped, max_batches, max_samples = _data(shared, loader, max_batches, max_samples)
        values, activity = _collect(model, batches, layer, device, shared=shared, call=call)
        selected, unit_cap, selection_note = _chosen(units, activity, max_units, values.shape[0])
        if not activity.any():
            return _inactive_report(sink, "ablation", layer, selection_note)
        replacement = values.mean(dim=0) if mode == "mean" else torch.zeros(values.shape[1])
        rows = []
        with preserved(model):
            baseline = _score(model, batches, device, loss_fn, metric, call=call)
            for unit in [None] if whole_layer else selected:
                mask = torch.zeros(values.shape[1])
                if unit is None:
                    mask.fill_(1)
                else:
                    mask[unit] = 1

                def edit(output, mask=mask):
                    weight = expand_units(mask, output)
                    return output * (1 - weight) + expand_units(replacement, output) * weight

                with intervene(model, {layer: edit}):
                    score = _score(model, batches, device, loss_fn, metric, call=call)
                label = f"layer {layer}" if unit is None else f"unit {unit} of layer {layer}"
                rows.append([label, score, score - baseline])
        rows.sort(key=lambda row: abs(row[2]), reverse=True)
        label = "metric" if metric is not None else "loss"
    return b.report(
        sink,
        _name("ablation", layer, sink),
        f"Ablation: {layer}",
        f"Replacing {len(rows)} {'layers' if whole_layer else 'units'} with {mode} values changed "
        f"the {label} by up to {abs(rows[0][2]):.4g} from {baseline:.4g}."
        + (selection_note if not whole_layer else "")
        + _limit_note(
            capped or (unit_cap and not whole_layer), max_batches, max_samples, max_units
        ),
        [
            b.tiles([{"label": f"Original {label}", "value": baseline}]),
            b.table(["Removed", label, "Change"], rows),
            b.bars(
                [{"label": row[0], "value": row[2]} for row in rows],
                value_label=f"Change in {label}",
                signed=True,
            ),
        ],
        params={
            "layer": layer,
            "units": selected,
            "mode": mode,
            "whole_layer": whole_layer,
            "max_batches": max_batches,
            "max_samples": max_samples,
            "max_units": max_units,
        },
        seconds=clock.seconds,
    )


def _gradient(model, inputs, layer, unit, call=None):
    with capture(model, [layer], detach=False) as seen:
        call_model(model, inputs, call)
        if layer not in seen:
            raise ValueError("the selected layer did not run")
        if not 0 <= unit < unit_count(seen[layer]):
            raise ValueError("unit is outside the layer's unit dimension")
        activation = unit_activations(seen[layer].cpu())[:, unit].sum()
        if not activation.requires_grad:
            return torch.zeros_like(inputs), float(activation.detach())
        gradient = torch.autograd.grad(activation, inputs, allow_unused=True)[0]
    return torch.zeros_like(inputs) if gradient is None else gradient, float(activation.detach())


def unit_attribution(
    sink: Sink | None,
    model: torch.nn.Module,
    inputs: torch.Tensor,
    layer: str,
    unit: int | None = None,
    baseline: torch.Tensor | None = None,
    steps: int = 32,
    max_samples: int = 8,
    max_features: int = 50,
    call: Callable | None = None,
) -> dict:
    """Input gradients, or integrated gradients along a straight path from a baseline."""
    if steps < 1 or steps > 512 or max_samples < 1 or not 1 <= max_features <= 200:
        raise ValueError("use 1 to 512 steps, positive max_samples and 1 to 200 max_features")
    if not inputs.is_floating_point():
        raise ValueError("input attribution needs floating point inputs")
    values = inputs[:max_samples].detach()
    base = None if baseline is None else torch.broadcast_to(baseline.to(values), inputs.shape)
    base = None if base is None else base[:max_samples]
    _, activity = _collect(model, [values], layer, values.device, call=call)
    if unit is not None and not 0 <= unit < len(activity):
        raise ValueError("unit is outside the layer's unit dimension")
    selected, _, note = _chosen(None if unit is None else [unit], activity, 1, len(values))
    if not activity.any():
        return _inactive_report(sink, "unit-attribution", layer, note)
    unit = selected[0]

    def compute(active_model, x, start):
        with preserved(active_model), torch.enable_grad():
            if start is None:
                return _gradient(
                    active_model, x.clone().requires_grad_(True), layer, unit, call=call
                )[0].cpu()
            total = torch.zeros_like(x, device="cpu")
            for index in range(steps + 1):
                point = (start + (x - start) * (index / steps)).detach().requires_grad_(True)
                gradient = _gradient(active_model, point, layer, unit, call=call)[0].cpu()
                total += gradient * (0.5 if index in (0, steps) else 1.0)
            return (x - start).cpu() * (total / steps)

    with timer() as clock:
        try:
            attribution = compute(model, values, base)
        except (RuntimeError, NotImplementedError):
            if values.device.type == "cpu":
                raise
            attribution = compute(
                copy.deepcopy(model).cpu(), values.cpu(), None if base is None else base.cpu()
            )
            note += " Input gradients were computed on a CPU copy after a device operation failed."
        contribution = attribution.detach().float().mean(dim=0)
        is_image = values.dim() == 3 or (values.dim() == 4 and values.shape[1] in (1, 3))
        method = "integrated gradients" if base is not None else "input gradients"
        if is_image:
            pixels = contribution.mean(dim=0) if values.dim() == 4 else contribution
            height, width = pixels.shape
            chosen = pixels.abs().flatten().argsort(descending=True, stable=True)[:10]
            display = pixels
            if height > 200 or width > 200:
                display = torch.nn.functional.adaptive_avg_pool2d(
                    pixels[None, None], (min(height, 200), min(width, 200))
                )[0, 0]
                note += " Heatmap pixels were averaged into at most 200 × 200 bins."
            blocks = [
                b.heatmap(
                    list(map(str, range(display.shape[0]))),
                    list(map(str, range(display.shape[1]))),
                    display.tolist(),
                    row_label="Row",
                    col_label="Column",
                    signed=True,
                ),
                b.table(
                    ["Row", "Column", "Mean contribution"],
                    [[int(i) // width, int(i) % width, float(pixels.flatten()[i])] for i in chosen],
                ),
            ]
        else:
            flat = contribution.flatten()
            chosen = flat.abs().argsort(descending=True, stable=True)[:max_features]
            blocks = [
                b.table(
                    ["Input feature", "Mean contribution"],
                    [[int(i), float(flat[i])] for i in chosen],
                )
            ]
        capped = len(inputs) > max_samples or (not is_image and flat.numel() > max_features)
    return b.report(
        sink,
        _name("unit-attribution", layer, sink),
        f"Input attribution: {layer}",
        f"Measured {method} for unit {unit} of layer {layer} across {len(values)} examples."
        + (
            f" Limited to {max_samples} examples and "
            f"{10 if is_image else max_features} displayed {'pixels' if is_image else 'features'}."
            if capped
            else ""
        )
        + note,
        blocks,
        params={
            "layer": layer,
            "unit": unit,
            "method": method,
            "steps": steps,
            "max_samples": max_samples,
            "max_features": max_features,
        },
        seconds=clock.seconds,
    )


def _rolled(values: torch.Tensor, shift: int, axis: int) -> torch.Tensor:
    """`torch.roll` along one axis, built from slices.

    DirectML has no roll operator and would fall back to the CPU for it on
    every step; narrowing and concatenating are supported everywhere.
    """
    size = values.shape[axis]
    shift %= size
    if shift == 0:
        return values
    tail = values.narrow(axis, size - shift, shift)
    head = values.narrow(axis, 0, size - shift)
    return torch.cat([tail, head], dim=axis)


def feature_visualization(
    sink: Sink | None,
    model: torch.nn.Module,
    layer: str,
    input_shape: Sequence[int],
    device: Any = "cpu",
    units: Sequence[int] | None = None,
    max_units: int = 4,
    steps: int = 64,
    max_seconds: float = 30.0,
    learning_rate: float = 0.05,
    jitter: int = 2,
    total_variation: float = 0.01,
    norm_penalty: float = 0.001,
    seed: int = 0,
    inputs: torch.Tensor | None = None,
    max_samples: int = 256,
    call: Callable | None = None,
) -> dict:
    """Find bounded images that activate chosen units, using regularised input ascent.

    Automatic selection requires analysis `inputs`. Explicit units can also be
    used without them; activity is then checked on a random initial image.
    """
    if len(input_shape) != 3 or input_shape[0] not in (1, 3) or min(input_shape) < 1:
        raise ValueError("input_shape must be (1 or 3 channels, height, width)")
    if (
        steps < 1
        or steps > 1000
        or max_seconds <= 0
        or learning_rate <= 0
        or jitter < 0
        or total_variation < 0
        or norm_penalty < 0
        or not 1 <= max_units <= 16
    ):
        raise ValueError("invalid optimization limits or regularization")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if max_samples < 1:
        raise ValueError("max_samples must be positive")
    if inputs is None:
        if units is None:
            raise ValueError("automatic unit selection needs analysis inputs")
        probe = torch.rand((1, *input_shape), generator=generator)
        source_note = " Activity was checked on a random initial input."
    else:
        probe = inputs[:max_samples]
        source_note = ""
    _, activity = _collect(model, [probe], layer, device, call=call)
    selected, unit_cap, note = _chosen(units, activity, max_units, len(probe))
    note += source_note
    if not activity.any():
        return _inactive_report(sink, "feature-visualization", layer, note)
    images, rows, groups = {}, [], []
    active_model, active_device = model, device
    start_time = time.perf_counter()
    with timer() as clock:
        for unit in selected:
            x = torch.rand((1, *input_shape), generator=generator).to(active_device)
            completed = 0
            with preserved(active_model), torch.enable_grad():
                for index in range(steps):
                    if time.perf_counter() - start_time >= max_seconds:
                        break
                    x = x.detach().requires_grad_(True)
                    offsets = torch.randint(-jitter, jitter + 1, (2,), generator=generator).tolist()
                    shifted = _rolled(_rolled(x, offsets[0], -2), offsets[1], -1)
                    try:
                        gradient, activation = _gradient(
                            active_model, shifted, layer, unit, call=call
                        )
                    except (RuntimeError, NotImplementedError):
                        if x.device.type == "cpu":
                            raise
                        active_model, active_device = copy.deepcopy(model).cpu(), "cpu"
                        active_model.eval()
                        x = x.detach().cpu().requires_grad_(True)
                        shifted = _rolled(_rolled(x, offsets[0], -2), offsets[1], -1)
                        gradient, activation = _gradient(
                            active_model, shifted, layer, unit, call=call
                        )
                        note += " Input ascent used a CPU copy after a device operation failed."
                    # Statistics and image regularisers run on CPU, including their gradients.
                    cpu = x.cpu()
                    penalty = norm_penalty * cpu.square().mean()
                    if cpu.shape[-2] > 1:
                        penalty = (
                            penalty
                            + total_variation * (cpu[..., 1:, :] - cpu[..., :-1, :]).square().mean()
                        )
                    if cpu.shape[-1] > 1:
                        penalty = (
                            penalty
                            + total_variation * (cpu[..., 1:] - cpu[..., :-1]).square().mean()
                        )
                    regularizer = torch.autograd.grad(penalty, x)[0].cpu()
                    gradient = torch.roll(gradient.detach().cpu(), [-v for v in offsets], (-2, -1))
                    gradient = gradient - regularizer
                    gradient = gradient / gradient.square().mean().sqrt().clamp(min=1e-8)
                    x = (x.detach().cpu() + learning_rate * gradient).clamp(0, 1).to(active_device)
                    completed = index + 1
                with torch.no_grad(), capture(active_model, [layer], to_cpu=True) as seen:
                    call_model(active_model, x, call)
                    activation = float(unit_activations(seen[layer])[0, unit])
            key = f"unit-{unit}"
            images[key] = _images(x)[0]
            rows.append([f"unit {unit} of layer {layer}", activation, completed])
            groups.append({"title": rows[-1][0], "items": [{"image_key": key}]})
            if time.perf_counter() - start_time >= max_seconds:
                break
    limited = unit_cap or len(rows) < len(selected) or any(row[2] < steps for row in rows)
    return b.report(
        sink,
        _name("feature-visualization", layer, sink),
        f"Optimized inputs: {layer}",
        f"Optimized {len(rows)} images for at most {steps} steps to activate individual units."
        + (f" Reached a limit of {max_units} units or {max_seconds:g} seconds." if limited else "")
        + note,
        [b.table(["Unit", "Final activation", "Steps"], rows), b.gallery(groups)],
        params={
            "layer": layer,
            "units": selected,
            "input_shape": list(input_shape),
            "max_samples": max_samples,
            "steps": steps,
            "max_units": max_units,
            "max_seconds": max_seconds,
            "learning_rate": learning_rate,
            "jitter": jitter,
            "total_variation": total_variation,
            "norm_penalty": norm_penalty,
            "seed": seed,
        },
        images=images,
        seconds=clock.seconds,
    )


def _run(kind: str, ctx: Context, sink: Sink, options: dict) -> None:
    require(ctx, "layers")
    layers = ctx.layers[: int(options.get("max_layers", 4))]
    common = {
        "max_batches": int(options.get("max_batches", 4)),
        "max_samples": int(options.get("max_samples", 256)),
        "max_units": int(options.get("max_units", 200 if kind == "dead_units" else 8)),
    }
    shared = None
    if kind in ("top_examples", "ablation", "dead_units"):
        require(ctx, "loader")
        # The three read the same data at the same layers, so the model runs over it once.
        key = (
            "units",
            id(ctx.loader),
            tuple(layers),
            common["max_batches"],
            common["max_samples"],
            id(ctx.call),
        )
        if key not in ctx.cache:
            ctx.cache[key] = collect(
                ctx.model,
                ctx.loader,
                layers,
                ctx.device,
                common["max_batches"],
                common["max_samples"],
                call=ctx.call,
            )
        shared = ctx.cache[key]
    for layer in layers:
        if kind in ("top_examples", "ablation", "dead_units"):
            if kind == "top_examples":
                top_examples(
                    sink,
                    ctx.model,
                    ctx.loader,
                    layer,
                    ctx.device,
                    units=options.get("units"),
                    top_k=int(options.get("top_k", 5)),
                    reduce=options.get("reduce", "mean"),
                    render=ctx.render,
                    shared=shared,
                    **common,
                    call=ctx.call,
                )
            elif kind == "dead_units":
                dead_units(
                    sink,
                    ctx.model,
                    ctx.loader,
                    layer,
                    ctx.device,
                    threshold=float(options.get("threshold", 1e-8)),
                    shared=shared,
                    **common,
                    call=ctx.call,
                )
            else:
                if ctx.metric is None and ctx.loss_fn is None:
                    raise Skip("needs metric or loss_fn in the analysis context")
                ablation(
                    sink,
                    ctx.model,
                    ctx.loader,
                    layer,
                    ctx.device,
                    ctx.loss_fn,
                    ctx.metric,
                    units=options.get("units"),
                    mode=options.get("mode", "zero"),
                    whole_layer=bool(options.get("whole_layer", False)),
                    shared=shared,
                    **common,
                    call=ctx.call,
                )
        else:
            if ctx.inputs is None:
                raise Skip("needs inputs in the analysis context")
            if not isinstance(ctx.inputs, torch.Tensor) or not ctx.inputs.is_floating_point():
                raise Skip("needs floating point inputs")
            if kind == "unit_attribution":
                unit_attribution(
                    sink,
                    ctx.model,
                    to_device(ctx.inputs, ctx.device),
                    layer,
                    unit=int(options["unit"]) if options.get("unit") is not None else None,
                    baseline=ctx.baseline,
                    steps=int(options.get("steps", 32)),
                    max_samples=int(options.get("max_samples", 8)),
                    max_features=int(options.get("max_features", 50)),
                    call=ctx.call,
                )
            else:
                if ctx.inputs.dim() != 4 or ctx.inputs.shape[1] not in (1, 3):
                    raise Skip("needs image inputs shaped (N, 1 or 3, H, W)")
                feature_visualization(
                    sink,
                    ctx.model,
                    layer,
                    ctx.inputs.shape[1:],
                    ctx.device,
                    units=options.get("units"),
                    inputs=ctx.inputs,
                    max_samples=common["max_samples"],
                    max_units=int(options.get("max_units", 4)),
                    steps=int(options.get("steps", 64)),
                    max_seconds=float(options.get("max_seconds", 30)),
                    learning_rate=float(options.get("learning_rate", 0.05)),
                    jitter=int(options.get("jitter", 2)),
                    total_variation=float(options.get("total_variation", 0.01)),
                    norm_penalty=float(options.get("norm_penalty", 0.001)),
                    seed=int(options.get("seed", 0)),
                    call=ctx.call,
                )


ANALYSES: dict[str, Callable[[Context, Sink, dict], None]] = {
    kind: (lambda ctx, sink, options, kind=kind: _run(kind, ctx, sink, options))
    for kind in (
        "top_examples",
        "unit_attribution",
        "ablation",
        "feature_visualization",
        "dead_units",
    )
}
