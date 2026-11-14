"""Loss-landscape slices: random directions, linear interpolation, trajectory PCA.

References: Li et al. 2018, "Visualizing the Loss Landscape of Neural Nets"
(filter-normalised random directions, PCA of the training trajectory) and
Goodfellow et al. 2015 (linear interpolation between solutions).

Cost: every grid point is one `evaluate_loss` pass over (at most) `max_batches`
batches, so a 21 x 21 plane is 441 passes. Losses are always evaluated in eval
mode. The model is restored (weights, buffers, per-module train/eval mode)
afterwards, even when `loss_fn` raises. `requires_grad` flags and `.grad` are
never touched.

Backend notes: eigendecompositions happen on the CPU in float64 on small
matrices; on the device only forward passes and float32 elementwise arithmetic
run. Weights are perturbed under `torch.no_grad()` with `param.copy_(...)`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch

from . import Context, LossFn, Sink, Skip, evaluate_loss, require, timer

__all__ = [
    "ANALYSES",
    "get_weights",
    "interpolate",
    "line_1d",
    "plane_2d",
    "random_direction",
    "set_weights",
    "state_direction",
    "trajectory_pca",
]

_EPS = 1e-10
_MIN_SPAN = 1e-3  # smallest grid half-extent for a degenerate trajectory
_NORMALIZATIONS = ("filter", "layer", "none")
_DIRECTION_LABELS = {
    "filter": "random, filter-normalized",
    "layer": "random, layer-normalized",
    "none": "random, unnormalized",
}


# --- weights and directions --------------------------------------------------


def get_weights(model: torch.nn.Module) -> list[torch.Tensor]:
    """Detached clones of all parameters, on each parameter's own device."""
    return [p.detach().clone() for p in model.parameters()]


def set_weights(model: torch.nn.Module, weights: Sequence[torch.Tensor]) -> None:
    """Copy `weights` (one tensor per parameter, any device) into the model's parameters."""
    params = list(model.parameters())
    if len(params) != len(weights):
        raise ValueError(f"expected {len(params)} weight tensors, got {len(weights)}")
    with torch.no_grad():
        for param, weight in zip(params, weights, strict=True):
            param.copy_(weight)


def random_direction(
    model: torch.nn.Module,
    generator: torch.Generator,
    normalization: str = "filter",
    ignore_bias_bn: bool = True,
) -> list[torch.Tensor]:
    """A random direction in weight space: one tensor per parameter.

    `generator` is a CPU generator. Normalisation: "filter" rescales each
    filter (slice along dim 0) of parameters with more than one dimension to
    the norm of the matching weight filter; "layer" rescales the whole tensor to
    the weight tensor's norm; "none" leaves the Gaussian raw. One-dimensional
    parameters (biases, norm scales) are zero when `ignore_bias_bn`, otherwise
    they are treated as a single filter ("filter"/"layer") or left raw ("none").
    """
    if normalization not in _NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {_NORMALIZATIONS}, got {normalization!r}")
    result = []
    for param in model.parameters():
        weight = param.detach().to("cpu", torch.float32)
        # Always draw, so toggling `ignore_bias_bn` does not shift the other directions.
        noise = torch.randn(weight.shape, generator=generator, dtype=torch.float32)
        if weight.dim() <= 1 and ignore_bias_bn:
            direction = torch.zeros_like(weight)
        elif normalization == "none":
            direction = noise
        elif normalization == "layer" or weight.dim() <= 1:
            direction = noise * (weight.norm() / (noise.norm() + _EPS))
        else:
            w_norm = weight.flatten(1).norm(dim=1)
            n_norm = noise.flatten(1).norm(dim=1)
            scale = (w_norm / (n_norm + _EPS)).reshape(-1, *([1] * (weight.dim() - 1)))
            direction = noise * scale
        result.append(direction.to(param.device, param.dtype))
    return result


def state_direction(
    model: torch.nn.Module,
    state_a: dict[str, torch.Tensor],
    state_b: dict[str, torch.Tensor],
) -> list[torch.Tensor]:
    """`state_b - state_a` restricted to the model's parameters, one tensor per parameter."""
    result = []
    for name, param in model.named_parameters():
        a = _entry(state_a, name, "state_a")
        b = _entry(state_b, name, "state_b")
        result.append(
            b.detach().to(param.device, param.dtype) - a.detach().to(param.device, param.dtype)
        )
    return result


def _entry(state: dict[str, torch.Tensor], name: str, label: str) -> torch.Tensor:
    if name not in state:
        raise KeyError(f"{label} has no entry {name!r}")
    return state[name]


# --- shared machinery -----------------------------------------------------------


def _load_state(model: torch.nn.Module, values: dict[str, torch.Tensor]) -> None:
    """Copy values into the live state-dict tensors (parameters and buffers) in place."""
    with torch.no_grad():
        for key, ref in model.state_dict().items():
            if key in values:
                ref.copy_(values[key])


@contextmanager
def _preserved(model: torch.nn.Module) -> Iterator[dict[str, torch.Tensor]]:
    """Yield a snapshot of the model's state; restore it and every module's mode on exit."""
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    modes = [(module, module.training) for module in model.modules()]
    try:
        yield state
    finally:
        _load_state(model, state)
        for module, training in modes:
            module.training = training


def _linspace(low: float, high: float, count: int) -> list[float]:
    if count < 2:
        raise ValueError("points must be at least 2")
    return [low + (high - low) * i / (count - 1) for i in range(count - 1)] + [float(high)]


def _move(
    params: list[torch.nn.Parameter],
    base: Sequence[torch.Tensor],
    terms: Sequence[tuple[float, Sequence[torch.Tensor]]],
) -> None:
    """Set each parameter to `base + sum(coef * direction)` under no_grad."""
    with torch.no_grad():
        for index, param in enumerate(params):
            value = base[index]
            for coef, direction in terms:
                value = value + coef * direction[index]
            param.copy_(value)


def _check_direction(
    model: torch.nn.Module, direction: Sequence[torch.Tensor], label: str
) -> list[torch.Tensor]:
    params = list(model.parameters())
    if len(direction) != len(params):
        raise ValueError(
            f"{label} has {len(direction)} tensors, the model has {len(params)} parameters"
        )
    result = []
    for param, tensor in zip(params, direction, strict=True):
        if tuple(tensor.shape) != tuple(param.shape):
            raise ValueError(
                f"{label}: shape {tuple(tensor.shape)} does not match {tuple(param.shape)}"
            )
        result.append(tensor.detach().to(param.device, param.dtype))
    return result


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(int(seed))


def _title(text: str, sink: Sink | None) -> str:
    step = getattr(sink, "step", None)
    return f"{text} at step {step}" if step is not None else text


def _record(
    sink: Sink | None,
    kind: str,
    name: str,
    title: str,
    data: dict[str, Any],
    params: dict[str, Any],
    seconds: float,
) -> dict[str, Any]:
    if sink is not None:
        sink.record(
            kind, f"{name}{sink.suffix()}", data, title=title, params=params, seconds=seconds
        )
    return data


def _evaluate_grid(
    model: torch.nn.Module,
    loss_fn: LossFn,
    loader: Iterable[Any],
    device: Any,
    base: Sequence[torch.Tensor],
    d1: Sequence[torch.Tensor],
    d2: Sequence[torch.Tensor],
    xs: Sequence[float],
    ys: Sequence[float],
    max_batches: int | None,
) -> list[list[float]]:
    """`result[i][j]` is the loss at `base + xs[j] * d1 + ys[i] * d2`."""
    params = list(model.parameters())
    result = []
    for y in ys:
        row = []
        for x in xs:
            _move(params, base, ((x, d1), (y, d2)))
            row.append(float(evaluate_loss(model, loss_fn, loader, device, max_batches)))
        result.append(row)
    return result


# --- analyses ------------------------------------------------------------------------


def line_1d(
    sink: Sink | None,
    model: torch.nn.Module,
    loss_fn: LossFn,
    loader: Iterable[Any],
    device: Any,
    direction: Sequence[torch.Tensor] | None = None,
    span: float = 1.0,
    points: int = 41,
    max_batches: int | None = None,
    seed: int = 0,
    normalization: str = "filter",
) -> dict[str, Any]:
    """Loss at `points` offsets in `[-span, span]` along one direction from the current weights.

    Without `direction`, a random one is drawn (see `random_direction`). Uses
    exactly `points` loss evaluations.
    """
    xs = _linspace(-span, span, points)
    with timer() as clock, _preserved(model) as original:
        if direction is None:
            vector = random_direction(model, _generator(seed), normalization)
            label = _DIRECTION_LABELS[normalization]
        else:
            vector = _check_direction(model, direction, "direction")
            label = "custom direction"
        base = [original[name] for name, _ in model.named_parameters()]
        params = list(model.parameters())
        losses = []
        for x in xs:
            _move(params, base, ((x, vector),))
            losses.append(float(evaluate_loss(model, loss_fn, loader, device, max_batches)))
    data = {
        "x": xs,
        "loss": losses,
        "x_label": "offset along direction",
        "direction": label,
        "markers": [{"x": 0.0, "label": "current weights"}],
    }
    settings = {
        "span": span,
        "points": points,
        "max_batches": max_batches,
        "seed": seed,
        "normalization": normalization,
        "custom_direction": direction is not None,
    }
    return _record(
        sink,
        "landscape_1d",
        "landscape-1d",
        _title("Loss along a direction", sink),
        data,
        settings,
        clock.seconds,
    )


def _interpolation_grid(points: int, extend: float) -> list[float]:
    """Evenly spaced alphas on `[-extend, 1 + extend]`, with the grid points nearest 0 and 1 snapped
    onto them exactly so the endpoint losses are on the grid."""
    if extend < 0:
        raise ValueError("extend must be non-negative")
    alphas = _linspace(-extend, 1.0 + extend, points)
    alphas[min(range(points), key=lambda i: abs(alphas[i]))] = 0.0
    alphas[min(range(points), key=lambda i: abs(alphas[i] - 1.0))] = 1.0
    return alphas


def interpolate(
    sink: Sink | None,
    model: torch.nn.Module,
    loss_fn: LossFn,
    loader: Iterable[Any],
    device: Any,
    state_a: dict[str, torch.Tensor],
    state_b: dict[str, torch.Tensor],
    points: int = 21,
    extend: float = 0.25,
    labels: tuple[str, str] = ("a", "b"),
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Loss along `(1 - alpha) * a + alpha * b` for alpha in `[-extend, 1 + extend]`.

    Every floating-point state entry (including batch-norm running statistics)
    is interpolated; other entries (such as `num_batches_tracked`) take
    `state_a`'s value. To keep the endpoint losses on the grid, the grid points
    nearest alpha = 0 and 1 are moved onto them (so spacing is uniform only up to
    half a step). `barrier` is the largest rise of the loss on [0, 1] above the
    straight line between the endpoint losses (0 if it never rises above).
    """
    alphas = _interpolation_grid(points, extend)
    with timer() as clock, _preserved(model):
        live = model.state_dict()
        entries: list[tuple[str, torch.Tensor, torch.Tensor | None]] = []
        for key, ref in live.items():
            a = _entry(state_a, key, "state_a").detach().to(ref.device, ref.dtype)
            if ref.is_floating_point():
                b = _entry(state_b, key, "state_b").detach().to(ref.device, ref.dtype)
                entries.append((key, a, b))
            else:
                entries.append((key, a, None))
        losses = []
        for alpha in alphas:
            with torch.no_grad():
                for key, a, b in entries:
                    live[key].copy_(a if b is None else (1.0 - alpha) * a + alpha * b)
            losses.append(float(evaluate_loss(model, loss_fn, loader, device, max_batches)))
    loss_a = losses[alphas.index(0.0)]
    loss_b = losses[alphas.index(1.0)]
    barrier = 0.0
    for alpha, loss in zip(alphas, losses, strict=True):
        if 0.0 <= alpha <= 1.0:
            rise = loss - ((1.0 - alpha) * loss_a + alpha * loss_b)
            if math.isfinite(rise):
                barrier = max(barrier, rise)
    data = {
        "x": alphas,
        "loss": losses,
        "x_label": "interpolation coefficient",
        "direction": "linear interpolation",
        "markers": [{"x": 0.0, "label": labels[0]}, {"x": 1.0, "label": labels[1]}],
        "barrier": barrier,
    }
    settings = {
        "points": points,
        "extend": extend,
        "max_batches": max_batches,
        "labels": list(labels),
    }
    return _record(
        sink,
        "landscape_1d",
        "interpolation",
        _title("Interpolation between checkpoints", sink),
        data,
        settings,
        clock.seconds,
    )


def plane_2d(
    sink: Sink | None,
    model: torch.nn.Module,
    loss_fn: LossFn,
    loader: Iterable[Any],
    device: Any,
    directions: Sequence[Sequence[torch.Tensor]] | None = None,
    span: float = 1.0,
    points: int = 21,
    max_batches: int | None = None,
    seed: int = 0,
    normalization: str = "filter",
) -> dict[str, Any]:
    """Loss on a `points x points` grid over two directions, centred on the current weights.

    Uses exactly `points * points` loss evaluations. `loss[i][j]` is the loss at
    `y[i]`, `x[j]`.
    """
    xs = _linspace(-span, span, points)
    with timer() as clock, _preserved(model) as original:
        if directions is None:
            generator = _generator(seed)
            d1 = random_direction(model, generator, normalization)
            d2 = random_direction(model, generator, normalization)
            label = _DIRECTION_LABELS[normalization]
        else:
            if len(directions) != 2:
                raise ValueError("directions must hold exactly two directions")
            d1 = _check_direction(model, directions[0], "directions[0]")
            d2 = _check_direction(model, directions[1], "directions[1]")
            label = "custom directions"
        base = [original[name] for name, _ in model.named_parameters()]
        grid = _evaluate_grid(model, loss_fn, loader, device, base, d1, d2, xs, xs, max_batches)
    data = {
        "x": xs,
        "y": list(xs),
        "loss": grid,
        "center": [0.0, 0.0],
        "directions": label,
        "trajectory": [],
    }
    settings = {
        "span": span,
        "points": points,
        "max_batches": max_batches,
        "seed": seed,
        "normalization": normalization,
        "custom_directions": directions is not None,
    }
    return _record(
        sink,
        "landscape_2d",
        "landscape-2d",
        _title("Loss surface", sink),
        data,
        settings,
        clock.seconds,
    )


def trajectory_pca(
    sink: Sink | None,
    model: torch.nn.Module,
    loss_fn: LossFn,
    loader: Iterable[Any],
    device: Any,
    trajectory: Sequence[tuple[int, dict[str, torch.Tensor]]],
    points: int = 21,
    margin: float = 0.3,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Loss on the plane of the top two principal directions of a training trajectory.

    `trajectory` is `[(step, state_dict), ...]`, oldest first, ending with the
    final weights. The differences of each checkpoint's parameters from the
    final ones are decomposed through their n x n Gram matrix (CPU, float64).
    The grid covers the projected trajectory plus `margin` times its extent on
    each side (at least a small positive span for a degenerate trajectory); the
    origin is the final checkpoint (its parameters and buffers are loaded into
    the model for the evaluation; the original state is restored afterwards).
    `explained` is each direction's share of the total squared distance of the
    checkpoints from the final one (uncentred). A direction that does not exist
    (rank-deficient trajectory) is zero and explains 0. The sign of each
    direction is chosen so the oldest checkpoint has a non-negative coordinate.
    """
    if len(trajectory) < 3:
        raise ValueError("trajectory_pca needs at least 3 checkpoints")
    if points < 2:
        raise ValueError("points must be at least 2")
    steps = [step for step, _ in trajectory]
    count = len(trajectory)
    with timer() as clock, _preserved(model):
        named = list(model.named_parameters())
        total = sum(p.numel() for _, p in named)
        diffs = torch.empty(count, total, dtype=torch.float32)
        for row, (_, state) in enumerate(trajectory):
            offset = 0
            for name, param in named:
                flat = _entry(state, name, f"checkpoint {row}").detach().reshape(-1)
                diffs[row, offset : offset + param.numel()] = flat.to("cpu", torch.float32)
                offset += param.numel()
        diffs -= diffs[-1].clone()

        chunk = 1 << 20
        gram = torch.zeros(count, count, dtype=torch.float64)
        for start in range(0, total, chunk):
            block = diffs[:, start : start + chunk].to(torch.float64)
            gram += block @ block.T
        gram = (gram + gram.T) / 2
        evals, evecs = torch.linalg.eigh(gram)
        evals = evals.clamp(min=0.0)
        trace = float(torch.trace(gram))
        order = [count - 1, count - 2]
        lam = [float(evals[i]) for i in order]
        vecs = [evecs[:, i].clone() for i in order]
        valid = [lam[0] > 0.0 and lam[k] > 1e-10 * lam[0] for k in range(2)]
        coords: list[list[float]] = []
        for k in range(2):
            if not valid[k]:
                coords.append([0.0] * count)
                continue
            if vecs[k][0] * math.sqrt(lam[k]) < 0:
                vecs[k] = -vecs[k]
            coords.append([math.sqrt(lam[k]) * float(vecs[k][i]) for i in range(count)])
        explained = [lam[k] / trace if valid[k] and trace > 0 else 0.0 for k in range(2)]

        flat_dirs = [torch.zeros(total, dtype=torch.float32) for _ in range(2)]
        for k in range(2):
            if not valid[k]:
                continue
            weights = (vecs[k] / math.sqrt(lam[k])).unsqueeze(0)
            for start in range(0, total, chunk):
                block = diffs[:, start : start + chunk].to(torch.float64)
                flat_dirs[k][start : start + chunk] = (weights @ block).squeeze(0).to(torch.float32)
        del diffs
        dirs: list[list[torch.Tensor]] = [[], []]
        for k in range(2):
            offset = 0
            for _, param in named:
                piece = flat_dirs[k][offset : offset + param.numel()].reshape(param.shape)
                dirs[k].append(piece.to(param.device, param.dtype))
                offset += param.numel()

        axes = []
        for k in range(2):
            low, high = min(coords[k]), max(coords[k])
            width = max(high - low, _MIN_SPAN)
            axes.append(_linspace(low - margin * width, high + margin * width, points))

        _load_state(model, {**trajectory[-1][1]})
        base = get_weights(model)
        grid = _evaluate_grid(
            model, loss_fn, loader, device, base, dirs[0], dirs[1], axes[0], axes[1], max_batches
        )
    data = {
        "x": axes[0],
        "y": axes[1],
        "loss": grid,
        "center": [0.0, 0.0],
        "directions": "pca of training trajectory",
        "trajectory": [
            {"x": coords[0][i], "y": coords[1][i], "step": steps[i]} for i in range(count)
        ],
        "explained": explained,
    }
    settings = {
        "points": points,
        "margin": margin,
        "max_batches": max_batches,
        "checkpoints": count,
        "steps": steps,
    }
    return _record(
        sink,
        "landscape_2d",
        "trajectory",
        _title("Training trajectory on the loss surface", sink),
        data,
        settings,
        clock.seconds,
    )


# --- entry points for `tt analyze` ------------------------------------------------------


def _common(options: dict[str, Any]) -> dict[str, Any]:
    return {"max_batches": options.get("max_batches", 4)}


def _run_line_1d(ctx: Context, sink: Sink, options: dict[str, Any]) -> None:
    require(ctx, "loss_fn", "loader")
    line_1d(
        sink,
        ctx.model,
        ctx.loss_fn,
        ctx.loader,
        ctx.device,
        span=float(options.get("span", 1.0)),
        points=int(options.get("points", 41)),
        seed=int(options.get("seed", 0)),
        normalization=str(options.get("normalization", "filter")),
        **_common(options),
    )


def _run_plane_2d(ctx: Context, sink: Sink, options: dict[str, Any]) -> None:
    require(ctx, "loss_fn", "loader")
    plane_2d(
        sink,
        ctx.model,
        ctx.loss_fn,
        ctx.loader,
        ctx.device,
        span=float(options.get("span", 1.0)),
        points=int(options.get("points", 21)),
        seed=int(options.get("seed", 0)),
        normalization=str(options.get("normalization", "filter")),
        **_common(options),
    )


def _run_trajectory(ctx: Context, sink: Sink, options: dict[str, Any]) -> None:
    require(ctx, "loss_fn", "loader", "trajectory")
    if len(ctx.trajectory) < 3:
        raise Skip("needs at least 3 checkpoints in ctx.trajectory")
    trajectory_pca(
        sink,
        ctx.model,
        ctx.loss_fn,
        ctx.loader,
        ctx.device,
        ctx.trajectory,
        points=int(options.get("points", 21)),
        margin=float(options.get("margin", 0.3)),
        **_common(options),
    )


def _run_interpolation(ctx: Context, sink: Sink, options: dict[str, Any]) -> None:
    require(ctx, "loss_fn", "loader", "trajectory")
    if len(ctx.trajectory) < 2:
        raise Skip("needs at least 2 checkpoints in ctx.trajectory")
    (first_step, first), (last_step, last) = ctx.trajectory[0], ctx.trajectory[-1]
    interpolate(
        sink,
        ctx.model,
        ctx.loss_fn,
        ctx.loader,
        ctx.device,
        first,
        last,
        points=int(options.get("points", 21)),
        extend=float(options.get("extend", 0.25)),
        labels=(f"step {first_step}", f"step {last_step}"),
        **_common(options),
    )


ANALYSES: dict[str, Callable[[Context, Sink, dict], None]] = {
    "landscape_1d": _run_line_1d,
    "landscape_2d": _run_plane_2d,
    "trajectory": _run_trajectory,
    "interpolation": _run_interpolation,
}
