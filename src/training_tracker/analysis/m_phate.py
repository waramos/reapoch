"""M-PHATE: a picture of how the hidden units of a network change over training.

After Gigante, Charles, Krishnaswamy and Mishne, "Visualizing the PHATE of Neural Networks"
(NeurIPS 2019), written from the paper. Every dot is one hidden unit at one point in training.
Two dots are close when the two units respond alike across a fixed batch of inputs, or when
they are the same unit at nearby times, so a unit's dots trace a path. Layers whose units fan
out are learning different things; units that stay in a clump are redundant; a path that
jumps is a unit that changed what it does.

The method, on a tensor of activations `(times, units, samples)`:

1. Each unit at each time is z-scored over the samples.
2. Within a time, units are joined by a kernel `exp(-(d / s) ** alpha)`, where `s` is the
   distance to the unit's k-th nearest unit (k = 2, alpha = 5).
3. Across times, a unit is joined to itself by a Gaussian kernel of one fixed width: the mean
   distance to the kappa-th nearest time. The paper uses kappa = 25 for 300 epochs; here it is
   kept in that proportion to the times used.
4. The kernel is made symmetric and row-normalised into a random walk, which is run for `t`
   steps. `t` is the knee of the von Neumann entropy of the walk, as in PHATE.
5. The dots are placed in two dimensions by multidimensional scaling of the distances between
   the logarithms of the walk's rows.

What differs from the authors' software, which this module does not use or copy: the scaling
is classical (one eigendecomposition) where PHATE refines it iteratively; the potential is the
logarithm of the paper's text, where its appendix sets PHATE's `gamma` to 0; and where PHATE
uses landmarks for large problems, this module bounds the problem: at most `max_timepoints`
times spread evenly over training and the most changeable units, `max_nodes` dots in all.
The kernel is dense, so 3,000 dots mean matrices of 36 MB each and about a quarter of a
gigabyte at the peak, on the CPU.

The activations come from an `ActivationRecorder` that ran during training, or, without one,
from the checkpoints the run kept (`[checkpoints] keep_every` keeps more of them).
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import torch

from . import Context, Sink, Skip, timer
from .activations import comparable, layer_activations, read_history, spread
from .hooks import _unshared

__all__ = ["ANALYSES", "embed", "m_phate"]


def _standardise(values: torch.Tensor) -> torch.Tensor:
    centred = values - values.mean(dim=-1, keepdim=True)
    return centred / centred.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)


def _kernel(values: torch.Tensor, k: int, alpha: float, kappa: int) -> torch.Tensor:
    """The multislice kernel over `times * units` nodes; node `time * units + unit`."""
    times, units, _ = values.shape
    size = times * units
    kernel = torch.zeros(size, size)
    for time in range(times):
        distances = torch.cdist(values[time], values[time])
        # Column 0 of the sorted distances is the unit itself.
        width = distances.sort(dim=1).values[:, min(k, units - 1)].clamp_min(1e-12)
        block = slice(time * units, (time + 1) * units)
        kernel[block, block] = torch.exp(-((distances / width[:, None]) ** alpha))
    by_unit = values.transpose(0, 1)  # (units, times, samples)
    across = torch.cdist(by_unit, by_unit)
    epsilon = across.sort(dim=-1).values[:, :, min(kappa, times - 1)].mean().clamp_min(1e-12)
    same_unit = torch.exp(-((across / epsilon) ** 2))
    steps = torch.arange(times) * units
    for unit in range(units):
        nodes = steps + unit
        kernel[nodes[:, None], nodes[None, :]] = same_unit[unit]
    return (kernel + kernel.T) / 2


def _diffusion_time(kernel: torch.Tensor, longest: int = 100) -> int:
    """The knee of the von Neumann entropy of the random walk, over 1 to `longest` steps."""
    # The walk's matrix has the eigenvalues of this symmetric one, which are real.
    scale = kernel.sum(dim=1).rsqrt()
    spectrum = torch.linalg.eigvalsh(kernel * scale[:, None] * scale[None, :]).abs()
    powers = spectrum[:, None] ** torch.arange(1, longest + 1)[None, :]
    share = powers / powers.sum(dim=0).clamp_min(1e-12)
    entropy = -(share * share.clamp_min(1e-12).log()).sum(dim=0)
    drop = entropy[0] - entropy[-1]
    # A walk that mixes in one step has no knee; rounding alone leaves a drop this small.
    if drop < 1e-4:
        return 1
    # The knee is where the curve is furthest below the straight line between its ends.
    line = torch.linspace(0, 1, longest)
    return int(((entropy[0] - entropy) / drop - line).argmax()) + 1


def embed(
    values: torch.Tensor,
    *,
    k: int = 2,
    alpha: float = 5.0,
    kappa: int | None = None,
    t: int | None = None,
) -> tuple[torch.Tensor, int]:
    """Two coordinates for each unit at each time, and the diffusion time used.

    `values` is `(times, units, samples)`. The result has `times * units` rows; row
    `time * units + unit` is that unit at that time.
    """
    values = values.detach().float().cpu()
    if values.dim() != 3 or values.shape[0] < 2 or values.shape[2] < 2:
        raise ValueError("values must be (times, units, samples) with two or more of each")
    times = values.shape[0]
    if kappa is None:
        kappa = max(2, min(25, round(times / 12)))
    kernel = _kernel(_standardise(values), int(k), float(alpha), int(kappa))
    steps = _diffusion_time(kernel) if t is None else int(t)
    walk = kernel / kernel.sum(dim=1, keepdim=True)
    del kernel
    potential = -torch.log(torch.linalg.matrix_power(walk, steps).clamp_min(0) + 1e-7)
    del walk
    squared = torch.cdist(potential, potential) ** 2
    del potential
    centred = -0.5 * (
        squared - squared.mean(dim=0) - squared.mean(dim=1, keepdim=True) + squared.mean()
    )
    del squared
    eigenvalues, vectors = torch.linalg.eigh(centred)
    points = (vectors[:, -2:] * eigenvalues[-2:].clamp_min(0).sqrt()).flip(1)
    # An eigenvector's sign is arbitrary. Fix it, so that the same history gives the same picture.
    for axis in range(2):
        if points[points[:, axis].abs().argmax(), axis] < 0:
            points[:, axis] = -points[:, axis]
    return points, steps


def _recorded(
    run_dir: Any, max_timepoints: int
) -> tuple[list[int], list[dict], int, dict[str, Any]] | None:
    directory, records = read_history(run_dir)
    same = comparable(records)
    if len(same) < 3:
        return None
    last = same[-1]
    chosen = [same[i] for i in spread(len(same), max_timepoints)]
    snapshots = [
        torch.load(directory / record["file"], map_location="cpu", weights_only=True)
        for record in chosen
    ]
    return [record["step"] for record in chosen], snapshots, len(same), last


def _from_checkpoints(
    ctx: Context, max_timepoints: int
) -> tuple[list[int], list[dict], int] | None:
    states = sorted(dict(ctx.trajectory).items())
    if len(states) < 3 or ctx.inputs is None or not ctx.layers:
        return None
    layers = list(dict.fromkeys(ctx.layers))
    chosen = [states[index] for index in spread(len(states), max_timepoints)]
    # A state that is the model's own would be overwritten by those loaded before it.
    chosen = [(step, _unshared(ctx.model, state)) for step, state in chosen]
    original = copy.deepcopy(ctx.model.state_dict())
    steps, snapshots = [], []
    try:
        for step, state in chosen:
            ctx.model.load_state_dict(state)
            snapshots.append(layer_activations(ctx.model, layers, ctx.inputs[:128]))
            steps.append(step)
    finally:
        ctx.model.load_state_dict(original)
    return steps, snapshots, len(states)


def m_phate(
    sink: Sink | None,
    ctx: Context,
    *,
    max_nodes: int = 3000,
    max_timepoints: int = 40,
    k: int = 2,
    alpha: float = 5.0,
    kappa: int | None = None,
    t: int | None = None,
) -> dict[str, Any]:
    """Embed the run's units over training and record the picture twice, coloured two ways.

    Uses the run's recorded activations, or else its checkpoints with `ctx.inputs` and
    `ctx.layers`. Raises `Skip` when there are fewer than three points in training to use.
    """
    max_nodes, max_timepoints = int(max_nodes), int(max_timepoints)
    if max_timepoints < 3 or max_nodes < 3 * max(1, int(k)):
        raise ValueError("max_timepoints must be at least 3, and max_nodes at least 3 * k")
    with timer() as clock:
        history = None if sink is None else _recorded(sink.run_dir, max_timepoints)
        found = None if history is None else history[:3]
        source = "recorded activations"
        if found is None:
            found = _from_checkpoints(ctx, max_timepoints)
            source = "checkpoints"
        if found is None:
            raise Skip(
                "needs three or more points in training: record activations while training with "
                "an ActivationRecorder, or keep more checkpoints ([checkpoints] keep_every) and "
                "give inputs and layers in the analysis context"
            )
        steps, snapshots, available = found
        layers = list(snapshots[0])
        # (times, units, samples) for each layer.
        stacks = {
            name: torch.stack([snapshot[name].float().T for snapshot in snapshots])
            for name in layers
        }
        widths = {name: int(stack.shape[1]) for name, stack in stacks.items()}
        # A recorder that was given a limit kept some of a layer's units, spread evenly. Its
        # columns are numbered here as the units they hold, and the layer by its own width.
        numbers = {name: list(range(width)) for name, width in widths.items()}
        full = dict(widths)
        if history is not None:
            said, limit = history[3].get("widths"), history[3].get("max_units")
            for name in layers:
                whole = said.get(name) if isinstance(said, dict) else None
                if type(whole) is int and type(limit) is int:
                    columns = spread(whole, limit)
                    if len(columns) == widths[name]:
                        numbers[name], full[name] = columns, whole
        # The kernel has (times * units) squared entries, so the units have to be limited. Keep
        # those whose response changed most over training, taking the layers in turn.
        budget = max(1, max_nodes // len(steps))
        ranked = {
            name: stack.var(dim=0).mean(dim=-1).argsort(descending=True, stable=True).tolist()
            for name, stack in stacks.items()
        }
        kept: dict[str, list[int]] = {name: [] for name in layers}
        for rank in range(max(widths.values())):
            for name in layers:
                if budget > 0 and rank < widths[name]:
                    kept[name].append(ranked[name][rank])
                    budget -= 1
        kept = {name: sorted(units) for name, units in kept.items()}
        values = torch.cat([stacks[name][:, kept[name]] for name in layers], dim=1)
        if values.shape[1] < 2:
            raise Skip("needs at least two units; raise max_nodes or use fewer time points")
        points, diffusion = embed(values, k=k, alpha=alpha, kappa=kappa, t=t)

    units = [[name, numbers[name][unit]] for name in layers for unit in kept[name]]
    # A few bands of training time, so that early and late can be told apart by colour.
    bands = min(6, len(steps))
    band_of = [index * bands // len(steps) for index in range(len(steps))]
    band_names = []
    for band in range(bands):
        inside = [step for step, b in zip(steps, band_of, strict=True) if b == band]
        band_names.append(
            f"step {inside[0]}" if len(inside) == 1 else f"steps {inside[0]} to {inside[-1]}"
        )
    colourings = {
        "time": ([band_of[i] for i in range(len(steps)) for _ in units], band_names),
        "layer": ([layers.index(name) for _ in steps for name, _ in units], layers),
    }
    shared = {
        "method": "m_phate",
        "layer": ", ".join(layers),
        "points": [[round(float(x), 5), round(float(y), 5)] for x, y in points.tolist()],
        "steps": steps,
        "units": units,
        "source": source,
        "diffusion_time": diffusion,
        "available_timepoints": available,
        "widths": full,
        "summary": (
            f"{len(units)} units of {len(layers)} layer(s) at {len(steps)} of {available} points "
            f"in training, from {source}. Row `i * {len(units)} + j` of `points` is unit j at "
            "the i-th step."
        ),
    }
    params = {
        "max_nodes": max_nodes,
        "max_timepoints": max_timepoints,
        "k": k,
        "alpha": alpha,
        "kappa": kappa,
        "t": t,
    }
    results = {}
    for colour, (labels, names) in colourings.items():
        data = {**shared, "colour": colour, "labels": labels, "label_names": names}
        results[colour] = data
        if sink is not None:
            sink.record(
                "embedding_2d",
                f"m-phate-{colour}{sink.suffix()}",
                data,
                title=f"M-PHATE of hidden units, coloured by {colour}",
                params=params,
                seconds=clock.seconds,
                # A recorded history is read and embedded on the CPU: the device the
                # command selected did none of this work, and its name is not put on it.
                backend="cpu" if history is not None and sink.backend else None,
            )
    return results["time"]


def _run(ctx: Context, sink: Sink, options: dict[str, Any]) -> None:
    names = ("max_nodes", "max_timepoints", "k", "alpha", "kappa", "t")
    m_phate(sink, ctx, **{name: options[name] for name in names if name in options})


ANALYSES: dict[str, Callable[[Context, Sink, dict], None]] = {"m_phate": _run}
