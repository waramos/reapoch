"""Loss-landscape slices: random directions, linear interpolation, trajectory PCA.

References: Li et al. 2018, "Visualizing the Loss Landscape of Neural Nets"
(filter-normalised random directions, PCA of the training trajectory) and
Goodfellow et al. 2015 (linear interpolation between solutions).

Cost: every grid point is one loss evaluation over (at most) `max_batches`
batches, so a 21 x 21 plane is 441 evaluations. Losses are always evaluated in
eval mode. The model is restored (weights, buffers, extra state, per-module
train/eval mode) afterwards, even when `loss_fn` raises. `requires_grad` flags
and `.grad` are never touched.

`chunk` says how many points are evaluated in one call of the model. With 1 the
weights are copied into the model point by point (`param.copy_(...)` under
`torch.no_grad()`). Above 1 the weights of several points are stacked and the
model runs once for all of them (`torch.func.vmap`). The losses agree to
rounding. What it gains was measured on a Radeon RX 5700 XT and an 8-core CPU:
a small fully connected model was 8 times faster on the GPU; a small
convolutional one 1.3 times, for 24 times the memory; a U-Net on 256 by 256
images was 1.6 times slower; and on the CPU nothing was faster. So with 0, the
choice `tt analyze` makes, points are stacked only on a GPU and only for a
model without convolutions, as many as fit in a share of the free memory. A
model or loss that cannot be stacked (it branches on values, or draws random
numbers in eval mode) is evaluated point by point, and the result says so.

Backend notes: eigendecompositions happen on the CPU in float64 on small
matrices; on the device only forward passes and float32 elementwise arithmetic
run.
"""

from __future__ import annotations

import copy
import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch

from . import Context, LossFn, Sink, Skip, batch_size, evaluate_loss, require, timer, to_device
from .hooks import _unshared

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
_MAX_CHUNK = 32  # the most points stacked into one call, whatever the memory
_CHUNK_ELSEWHERE = 4  # on a device whose free memory cannot be read
_MEMORY_SHARE = 0.4  # of the device's free memory that stacked points may take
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


def _load_state(model: torch.nn.Module, values: dict[str, Any]) -> None:
    """Copy values into the live state-dict tensors (parameters and buffers) in place, and
    hand each module's extra state back through its `set_extra_state`."""
    with torch.no_grad():
        for key, ref in model.state_dict().items():
            if key not in values:
                continue
            if isinstance(ref, torch.Tensor):
                ref.copy_(values[key])
                continue
            path, _, name = key.rpartition(".")
            if name != "_extra_state":
                continue  # an entry a state-dict hook adds, say: there is nothing to copy it into
            module = model.get_submodule(path)
            # Only to a module that takes it back, as load_state_dict does; and a copy, so that
            # what the module changes later is neither the snapshot nor the caller's checkpoint.
            if type(module).set_extra_state is not torch.nn.Module.set_extra_state:
                module.set_extra_state(copy.deepcopy(values[key]))


@contextmanager
def _preserved(model: torch.nn.Module) -> Iterator[dict[str, Any]]:
    """Yield a snapshot of the model's state; restore it and every module's mode on exit."""
    # Extra state can be any object, and may be one the module goes on changing.
    state = {
        key: value.detach().clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
        for key, value in model.state_dict().items()
    }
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


class _LossOf(torch.nn.Module):
    """`loss_fn(model, batch)` as a module, so its weights can be swapped for a call."""

    def __init__(self, model: torch.nn.Module, loss_fn: LossFn) -> None:
        super().__init__()
        self.model = model
        self._loss_fn = loss_fn

    def forward(self, batch: Any) -> torch.Tensor:
        return self._loss_fn(self.model, batch)


def _combine(
    anchors: Sequence[dict[str, torch.Tensor]], coefs: Sequence[float], key: str
) -> torch.Tensor:
    """`sum(coef * anchor[key])`, left to right, over the anchors that have the key."""
    value = None
    for coef, anchor in zip(coefs, anchors, strict=True):
        if key in anchor:
            term = coef * anchor[key]
            value = term if value is None else value + term
    return value


def _varying(
    anchors: Sequence[dict[str, torch.Tensor]], coefs: Sequence[Sequence[float]]
) -> list[str]:
    """The keys whose value differs from point to point.

    A key varies when some anchor that is not zero for it has a coefficient that changes
    between points. On a surface the first anchor keeps the coefficient 1; along a line
    between two checkpoints both coefficients change, so an entry that is zero at the far
    end still moves.
    """
    moving = [
        index
        for index in range(len(anchors))
        if any(point[index] != coefs[0][index] for point in coefs)
    ]
    keys = []
    for key in anchors[0]:
        if any(key in anchors[i] and bool(anchors[i][key].any()) for i in moving):
            keys.append(key)
    return keys


def _stacking_pays(model: torch.nn.Module, device: Any) -> bool:
    """Whether stacked points were measured to be faster for this kind of model and device."""
    if torch.device(device).type == "cpu":
        return False
    # Stacked convolutions become grouped ones, which were slower or no faster where measured.
    return not any(isinstance(m, torch.nn.modules.conv._ConvNd) for m in model.modules())


def _device_module(device: Any) -> Any:
    """The torch CUDA or XPU module for `device`, or None elsewhere."""
    device_type = torch.device(device).type
    if device_type in ("cuda", "xpu"):
        return getattr(torch, device_type, None)
    return None


def _auto_chunk(device: Any, forward_bytes: int) -> int:
    """How many points to stack, from the device's free memory and what one point took."""
    backend = _device_module(device)
    if backend is None:
        return _CHUNK_ELSEWHERE
    try:
        free, _total = backend.mem_get_info(device)
    except Exception:  # noqa: BLE001 - a build without the query still evaluates
        return _CHUNK_ELSEWHERE
    return int(max(1, min(_MAX_CHUNK, _MEMORY_SHARE * free // max(forward_bytes, 1))))


def _forward_bytes(
    model: torch.nn.Module, loss_fn: LossFn, loader: Iterable[Any], device: Any
) -> int:
    """Peak device memory one loss evaluation of one batch adds, or 0 where it cannot be read."""
    backend = _device_module(device)
    if backend is None:
        return 0
    try:
        before = backend.memory_allocated(device)
        backend.reset_peak_memory_stats(device)
        evaluate_loss(model, loss_fn, loader, device, max_batches=1)
        return max(0, int(backend.max_memory_allocated(device)) - int(before))
    except Exception:  # noqa: BLE001
        return 0


def _is_out_of_memory(exc: BaseException) -> bool:
    return isinstance(exc, getattr(torch, "OutOfMemoryError", ())) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


def _stacked_losses(
    model: torch.nn.Module,
    loss_fn: LossFn,
    loader: Iterable[Any],
    device: Any,
    stacked: dict[str, torch.Tensor],
    count: int,
    max_batches: int | None,
) -> list[float]:
    """Mean loss for each of `count` sets of weights, the model called once for each batch."""
    wrapper = _LossOf(model, loss_fn)
    state = {f"model.{key}": value for key, value in stacked.items()}
    total = torch.zeros(count, dtype=torch.float64)
    seen = 0
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            batch = to_device(batch, device)
            size = batch_size(batch) or 1

            def one(weights: dict[str, torch.Tensor], batch: Any = batch) -> torch.Tensor:
                return torch.func.functional_call(wrapper, weights, (batch,))

            losses = torch.func.vmap(one)(state)
            if tuple(losses.shape) != (count,):
                raise ValueError("loss_fn must return one number")
            total += losses.detach().to("cpu", torch.float64) * size
            seen += size
    return (total / seen).tolist() if seen else [float("nan")] * count


def _evaluate_points(
    model: torch.nn.Module,
    loss_fn: LossFn,
    loader: Iterable[Any],
    device: Any,
    anchors: Sequence[dict[str, torch.Tensor]],
    coefs: Sequence[Sequence[float]],
    max_batches: int | None,
    chunk: int = 1,
) -> tuple[list[float], dict[str, Any]]:
    """The loss at each point, and how it was computed.

    A point's weights are `sum(coefs[point][k] * anchors[k])`: an anchor maps the names of
    the model's state (parameters, and buffers where they move) to tensors on the device.
    The second result is `{"chunk": points in one call, "note": why it fell back, if it did}`.
    """
    if chunk < 0:
        raise ValueError("chunk must be 0 (chosen from free memory) or more")
    # An anchor that is the model's own state would change as each point is written.
    anchors = [_unshared(model, anchor) for anchor in anchors]
    if max_batches is not None:
        # The same batches at every point. A loader that shuffles would give each point
        # other examples, and the curve would show the sampling as well as the weights.
        loader = list(itertools.islice(iter(loader), max_batches))
    live = model.state_dict()
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    note = None
    try:
        varying = _varying(anchors, coefs)
        if chunk == 0 and not _stacking_pays(model, device):
            chunk = 1
        elif chunk == 0:
            # One point first: it measures what a point costs in memory.
            with torch.no_grad():
                for key in anchors[0]:
                    live[key].copy_(_combine(anchors, coefs[0], key))
            chunk = _auto_chunk(device, _forward_bytes(model, loss_fn, loader, device))
        chunk = max(1, min(chunk, _MAX_CHUNK, len(coefs)))
        losses: list[float] = []
        if chunk > 1 and varying:
            with torch.no_grad():
                for key in anchors[0]:
                    if key not in varying:
                        # The same at every point: set once, and left out of the stack.
                        live[key].copy_(_combine(anchors, coefs[0], key))
            start = 0
            while start < len(coefs) and chunk > 1:
                part = coefs[start : start + chunk]
                try:
                    stacked = {}
                    for key in varying:
                        shape = (len(part),) + (1,) * anchors[0][key].dim()
                        value = None
                        for k, anchor in enumerate(anchors):
                            if key not in anchor:
                                continue
                            weights = torch.tensor(
                                [c[k] for c in part], dtype=anchor[key].dtype, device=device
                            ).reshape(shape)
                            term = weights * anchor[key].unsqueeze(0)
                            value = term if value is None else value + term
                        stacked[key] = value
                    losses += _stacked_losses(
                        model, loss_fn, loader, device, stacked, len(part), max_batches
                    )
                    start += len(part)
                except Exception as exc:  # noqa: BLE001 - whatever stops stacking, go one by one
                    stacked = {}
                    if _is_out_of_memory(exc):
                        chunk //= 2
                        backend = _device_module(device)
                        if backend is not None and hasattr(backend, "empty_cache"):
                            backend.empty_cache()
                        note = f"out of memory when stacking points; continued with {chunk}"
                    elif start:
                        raise  # it worked for earlier points, so this is a real failure
                    else:
                        chunk = 1
                        note = f"points evaluated one at a time: {type(exc).__name__}: {exc}"[:300]
            coefs = coefs[start:]
        for point in coefs:
            with torch.no_grad():
                for key in anchors[0]:
                    live[key].copy_(_combine(anchors, point, key))
            losses.append(float(evaluate_loss(model, loss_fn, loader, device, max_batches)))
    finally:
        for module, training in modes:
            module.training = training
    return losses, {"chunk": chunk, **({"note": note} if note else {})}


def _named(model: torch.nn.Module, tensors: Sequence[torch.Tensor]) -> dict[str, torch.Tensor]:
    names = [name for name, _ in model.named_parameters()]
    return dict(zip(names, tensors, strict=True))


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
    chunk: int = 1,
) -> tuple[list[list[float]], dict[str, Any]]:
    """`result[i][j]` is the loss at `base + xs[j] * d1 + ys[i] * d2`."""
    anchors = [_named(model, base), _named(model, d1), _named(model, d2)]
    coefs = [(1.0, x, y) for y in ys for x in xs]
    losses, how = _evaluate_points(
        model, loss_fn, loader, device, anchors, coefs, max_batches, chunk
    )
    width = len(xs)
    return [losses[row * width : (row + 1) * width] for row in range(len(ys))], how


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
    chunk: int = 1,
) -> dict[str, Any]:
    """Loss at `points` offsets in `[-span, span]` along one direction from the current weights.

    Without `direction`, a random one is drawn (see `random_direction`). Uses
    exactly `points` loss evaluations; `chunk` is how many share a call of the
    model (see the module's notes).
    """
    xs = _linspace(-span, span, points)
    with timer() as clock, _preserved(model) as original:
        if direction is None:
            vector = random_direction(model, _generator(seed), normalization)
            label = _DIRECTION_LABELS[normalization]
        else:
            vector = _check_direction(model, direction, "direction")
            label = "custom direction"
        base = {name: original[name] for name, _ in model.named_parameters()}
        losses, how = _evaluate_points(
            model,
            loss_fn,
            loader,
            device,
            [base, _named(model, vector)],
            [(1.0, x) for x in xs],
            max_batches,
            chunk,
        )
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
        **how,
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
    chunk: int = 1,
) -> dict[str, Any]:
    """Loss along `(1 - alpha) * a + alpha * b` for alpha in `[-extend, 1 + extend]`.

    Every floating-point state entry (including batch-norm running statistics)
    is interpolated; other entries (such as `num_batches_tracked`, or a module's
    extra state) take `state_a`'s value. To keep the endpoint losses on the grid,
    the grid points nearest alpha = 0 and 1 are moved onto them (so spacing is
    uniform only up to half a step). `barrier` is the largest rise of the loss on
    [0, 1] above the straight line between the endpoint losses (0 if it never
    rises above).
    """
    alphas = _interpolation_grid(points, extend)
    with timer() as clock, _preserved(model):
        start: dict[str, torch.Tensor] = {}
        end: dict[str, torch.Tensor] = {}
        fixed: dict[str, Any] = {}
        for key, ref in model.state_dict().items():
            a = _entry(state_a, key, "state_a")
            if not isinstance(ref, torch.Tensor):
                fixed[key] = a  # a module's extra state, which cannot be interpolated
                continue
            a = a.detach().to(ref.device, ref.dtype)
            if ref.is_floating_point():
                start[key] = a
                end[key] = _entry(state_b, key, "state_b").detach().to(ref.device, ref.dtype)
            else:
                fixed[key] = a
        _load_state(model, fixed)
        losses, how = _evaluate_points(
            model,
            loss_fn,
            loader,
            device,
            [start, end],
            [(1.0 - alpha, alpha) for alpha in alphas],
            max_batches,
            chunk,
        )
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
        **how,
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
    chunk: int = 1,
) -> dict[str, Any]:
    """Loss on a `points x points` grid over two directions, centred on the current weights.

    Uses exactly `points * points` loss evaluations, `chunk` of them in each
    call of the model. `loss[i][j]` is the loss at `y[i]`, `x[j]`.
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
        grid, how = _evaluate_grid(
            model, loss_fn, loader, device, base, d1, d2, xs, xs, max_batches, chunk
        )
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
        **how,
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
    chunk: int = 1,
) -> dict[str, Any]:
    """Loss on the plane of the top two principal directions of a training trajectory.

    `trajectory` is `[(step, state_dict), ...]`, oldest first, ending with the
    final weights. The differences of each checkpoint's parameters from the
    final ones are decomposed through their n x n Gram matrix (CPU, float64).
    The grid covers the projected trajectory plus `margin` times its extent on
    each side (at least a small positive span for a degenerate trajectory); the
    origin is the final checkpoint (its parameters, buffers and extra state are
    loaded into the model for the evaluation; the original state is restored
    afterwards).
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

        block_size = 1 << 20
        gram = torch.zeros(count, count, dtype=torch.float64)
        for start in range(0, total, block_size):
            block = diffs[:, start : start + block_size].to(torch.float64)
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
            for start in range(0, total, block_size):
                block = diffs[:, start : start + block_size].to(torch.float64)
                flat_dirs[k][start : start + block_size] = (
                    (weights @ block).squeeze(0).to(torch.float32)
                )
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
        grid, how = _evaluate_grid(
            model,
            loss_fn,
            loader,
            device,
            base,
            dirs[0],
            dirs[1],
            axes[0],
            axes[1],
            max_batches,
            chunk,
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
        **how,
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
    # 0: as many points in one call as the device's free memory allows, 1 on the CPU.
    return {"max_batches": options.get("max_batches", 4), "chunk": int(options.get("chunk", 0))}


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
