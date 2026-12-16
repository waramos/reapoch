"""Input attribution: which parts of an input drive a model's output.

Methods (all return CPU tensors):

- `saliency`, `gradient_x_input`, `integrated_gradients`, `smoothgrad`: gradient based, shaped
  like the inputs.
- `occlusion`: drop in the score when a window is blanked, `(N, H, W)`.
- `grad_cam`: class activation map from a chosen layer, `(N, H, W)`.
- `attention_rollout`: token-to-token flow through attention layers, `(N, T, T)`.
- `layer_integrated_gradients`: integrated gradients at a layer's output, for inputs that are
  not differentiable (token ids), `(N, T)`.
- `gradient_shap`, `kernel_shap`, `deep_shap`: Shapley values against a background of inputs,
  signed and shaped like the inputs. `deep_shap` needs the Captum package.

Conventions:

- `forward(inputs)` takes a tensor on the device and returns scores `(N, classes)` or one scalar
  per example `(N,)`. `targets` holds class indices `(N,)`; when None the arg-max class is used
  (for `(N,)` outputs the output itself is attributed). The default target is decided once, on
  the clean input, so every point on a path or noisy copy explains the same class.
- Nothing is left changed: hooks are removed, train/eval mode is restored (for the modules found
  in `forward`'s closure, or the `model` argument), gradients are taken with `torch.autograd.grad`
  so no `.grad` is populated, and the caller's tensors are never given `requires_grad`.
- The device only runs forward and backward passes and float32 arithmetic; results move to the
  CPU before any post-processing. Noise comes from a seeded CPU generator.
"""

from __future__ import annotations

import functools
import inspect
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812

from . import (
    Context,
    Sink,
    Skip,
    _resolve_colormap,
    normalize01,
    overlay,
    require,
    timer,
    to_device,
)
from .activations import spread

__all__ = [
    "ANALYSES",
    "attention_rollout",
    "attribute_images",
    "attribute_tokens",
    "deep_shap",
    "gradient_shap",
    "gradient_x_input",
    "grad_cam",
    "integrated_gradients",
    "kernel_shap",
    "layer_integrated_gradients",
    "occlusion",
    "saliency",
    "smoothgrad",
    "to_heatmap",
]

Forward = Callable[[torch.Tensor], torch.Tensor]


# --- shared helpers ----------------------------------------------------------


def _find_modules(*objects: Any) -> list[torch.nn.Module]:
    """Modules reachable from callables: the module itself, bound methods, partials, closures."""
    found: list[torch.nn.Module] = []
    seen: set[int] = set()

    def visit(obj: Any, depth: int = 0) -> None:
        if obj is None or id(obj) in seen or depth > 4:
            return
        seen.add(id(obj))
        if isinstance(obj, torch.nn.Module):
            found.append(obj)
            return
        if isinstance(obj, functools.partial):
            visit(obj.func, depth + 1)
            for arg in (*obj.args, *obj.keywords.values()):
                visit(arg, depth + 1)
            return
        visit(getattr(obj, "__self__", None), depth + 1)
        for cell in getattr(obj, "__closure__", None) or ():
            try:
                visit(cell.cell_contents, depth + 1)
            except ValueError:  # empty cell
                continue

    for obj in objects:
        visit(obj)
    return found


@contextmanager
def _eval_mode(forward: Any, model: torch.nn.Module | None = None, *extra: Any) -> Iterator[None]:
    """Put the modules behind `forward` in eval mode, then restore every submodule's flag."""
    roots = _find_modules(forward, model, *extra)
    states = [(m, m.training) for root in roots for m in root.modules()]
    for root in roots:
        root.eval()
    try:
        yield
    finally:
        for module, training in states:
            module.training = training


def _prep(inputs: torch.Tensor) -> torch.Tensor:
    x = inputs.detach()
    return x if x.is_floating_point() else x.float()


def _select(output: torch.Tensor, targets: torch.Tensor | None) -> torch.Tensor:
    """The one scalar per example to explain: the target class score, or the output itself."""
    if output.dim() == 1:
        return output
    if output.dim() != 2:
        raise ValueError(f"forward must return (N,) or (N, classes); got {tuple(output.shape)}")
    index = output.detach().argmax(dim=1) if targets is None else targets.to(output.device)
    return output.gather(1, index.long().reshape(-1, 1)).squeeze(1)


def _slice(targets: torch.Tensor | None, start: int, stop: int) -> torch.Tensor | None:
    return None if targets is None else targets[start:stop]


@torch.no_grad()
def _resolve_targets(
    forward: Forward, x: torch.Tensor, targets: torch.Tensor | None, batch: int
) -> torch.Tensor | None:
    """Explicit targets on the device, or the arg-max class per example, or None for `(N,)`."""
    if targets is not None:
        return targets.detach().to(x.device).long().reshape(-1)
    picks = []
    for start in range(0, len(x), batch):
        output = forward(x[start : start + batch])
        if output.dim() == 1:
            return None
        picks.append(output.argmax(dim=1))
    return torch.cat(picks) if picks else None


@torch.no_grad()
def _scores(
    forward: Forward, x: torch.Tensor, targets: torch.Tensor | None, batch: int
) -> torch.Tensor:
    """Target score per example, on the CPU."""
    out = [
        _select(forward(x[s : s + batch]), _slice(targets, s, s + batch)).detach().float().cpu()
        for s in range(0, len(x), batch)
    ]
    return torch.cat(out) if out else torch.zeros(0)


def _input_grad(forward: Forward, x: torch.Tensor, targets: torch.Tensor | None) -> torch.Tensor:
    """Gradient of the target score with respect to a detached copy of `x`."""
    with torch.enable_grad():
        leaf = x.detach().clone().requires_grad_(True)
        score = _select(forward(leaf), targets)
        (grad,) = torch.autograd.grad(score.sum(), leaf, allow_unused=True)
    return torch.zeros_like(leaf) if grad is None else grad.detach()


def _resolve_layer(model: torch.nn.Module, layer: torch.nn.Module | str) -> torch.nn.Module:
    if isinstance(layer, torch.nn.Module):
        return layer
    modules = dict(model.named_modules())
    if layer not in modules:
        names = [name for name in modules if name][:8]
        raise KeyError(f"unknown layer {layer!r}; available layers include {names}")
    return modules[layer]


def _chunks(total: int, size: int) -> range:
    return range(0, total, max(1, int(size)))


# --- gradient methods ----------------------------------------------------------


def saliency(
    forward: Forward,
    inputs: torch.Tensor,
    targets: torch.Tensor | None = None,
    *,
    batch: int = 64,
    model: torch.nn.Module | None = None,
) -> torch.Tensor:
    """Absolute gradient of the target score with respect to the input (Simonyan et al. 2014)."""
    x = _prep(inputs)
    with _eval_mode(forward, model):
        tg = _resolve_targets(forward, x, targets, batch)
        grads = [
            _input_grad(forward, x[s : s + batch], _slice(tg, s, s + batch))
            for s in _chunks(len(x), batch)
        ]
    return torch.cat(grads).abs().cpu()


def gradient_x_input(
    forward: Forward,
    inputs: torch.Tensor,
    targets: torch.Tensor | None = None,
    *,
    batch: int = 64,
    model: torch.nn.Module | None = None,
) -> torch.Tensor:
    """Signed gradient times input."""
    x = _prep(inputs)
    with _eval_mode(forward, model):
        tg = _resolve_targets(forward, x, targets, batch)
        grads = [
            _input_grad(forward, x[s : s + batch], _slice(tg, s, s + batch))
            for s in _chunks(len(x), batch)
        ]
    return (torch.cat(grads) * x).cpu()


def integrated_gradients(
    forward: Forward,
    inputs: torch.Tensor,
    targets: torch.Tensor | None = None,
    baseline: torch.Tensor | None = None,
    steps: int = 32,
    batch: int = 16,
    *,
    model: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrated gradients (Sundararajan et al. 2017), midpoint Riemann sum.

    Returns `(attributions, delta)`; `delta[i]` is `sum(attributions[i]) - (f(x) - f(baseline))`.
    """
    x = _prep(inputs)
    if baseline is None:
        base = torch.zeros_like(x)
    else:
        base = torch.broadcast_to(baseline.detach().to(device=x.device, dtype=x.dtype), x.shape)
    steps = max(1, int(steps))
    attributions, deltas = [], []
    with _eval_mode(forward, model):
        tg = _resolve_targets(forward, x, targets, batch)
        for i in range(len(x)):
            xi, bi, ti = x[i : i + 1], base[i : i + 1], _slice(tg, i, i + 1)
            diff = xi - bi
            total = torch.zeros_like(xi)
            for start in _chunks(steps, batch):
                count = min(batch, steps - start)
                k = torch.arange(start, start + count, device=x.device, dtype=torch.float32)
                alphas = ((k + 0.5) / steps).to(x.dtype).reshape(-1, *([1] * (x.dim() - 1)))
                points = bi + alphas * diff
                chunk_targets = None if ti is None else ti.expand(count)
                grad = _input_grad(forward, points, chunk_targets)
                total = total + grad.sum(dim=0, keepdim=True)
            attribution = (diff * (total / steps)).cpu()
            gap = _scores(forward, xi, ti, 1) - _scores(forward, bi, ti, 1)
            attributions.append(attribution)
            deltas.append(attribution.sum() - gap.sum())
    return torch.cat(attributions), torch.stack(deltas)


def smoothgrad(
    forward: Forward,
    inputs: torch.Tensor,
    targets: torch.Tensor | None = None,
    samples: int = 16,
    noise: float = 0.1,
    seed: int = 0,
    batch: int = 16,
    *,
    model: torch.nn.Module | None = None,
) -> torch.Tensor:
    """Mean absolute gradient over noisy copies (Smilkov et al. 2017).

    `noise` is the noise standard deviation as a fraction of each example's value range.
    """
    x = _prep(inputs)
    samples = max(1, int(samples))
    generator = torch.Generator().manual_seed(int(seed))
    results = []
    with _eval_mode(forward, model):
        tg = _resolve_targets(forward, x, targets, batch)
        for i in range(len(x)):
            xi, ti = x[i : i + 1], _slice(tg, i, i + 1)
            sigma = float(noise) * float((xi.max() - xi.min()).item())
            total = torch.zeros_like(xi)
            for start in _chunks(samples, batch):
                count = min(batch, samples - start)
                eps = torch.randn((count, *xi.shape[1:]), generator=generator)
                points = xi + sigma * eps.to(device=x.device, dtype=x.dtype)
                chunk_targets = None if ti is None else ti.expand(count)
                grad = _input_grad(forward, points, chunk_targets)
                total = total + grad.abs().sum(dim=0, keepdim=True)
            results.append((total / samples).cpu())
    return torch.cat(results)


# --- occlusion -------------------------------------------------------------------


def _positions(size: int, window: int, stride: int) -> list[int]:
    spots = list(range(0, size - window + 1, max(1, stride)))
    if spots[-1] != size - window:
        spots.append(size - window)
    return spots


def occlusion(
    forward: Forward,
    inputs: torch.Tensor,
    targets: torch.Tensor | None = None,
    window: int = 4,
    stride: int = 4,
    value: float = 0.0,
    batch: int = 64,
    *,
    model: torch.nn.Module | None = None,
) -> torch.Tensor:
    """Drop in the target score when each window is replaced by `value`: `(N, H, W)`.

    Overlapping windows are averaged. Positive means the region supports the target.
    """
    if inputs.dim() != 4:
        raise ValueError(f"occlusion needs (N, C, H, W) inputs; got {tuple(inputs.shape)}")
    x = _prep(inputs)
    _, _, height, width = x.shape
    win_h, win_w = max(1, min(window, height)), max(1, min(window, width))
    spots = [
        (top, left)
        for top in _positions(height, win_h, stride)
        for left in _positions(width, win_w, stride)
    ]
    maps = []
    with _eval_mode(forward, model), torch.no_grad():
        tg = _resolve_targets(forward, x, targets, batch)
        for i in range(len(x)):
            xi, ti = x[i : i + 1], _slice(tg, i, i + 1)
            base = float(_scores(forward, xi, ti, 1)[0])
            total = torch.zeros(height, width)
            count = torch.zeros(height, width)
            for start in _chunks(len(spots), batch):
                group = spots[start : start + batch]
                copies = xi.expand(len(group), *xi.shape[1:]).clone()
                for j, (top, left) in enumerate(group):
                    copies[j, :, top : top + win_h, left : left + win_w] = value
                chunk_targets = None if ti is None else ti.expand(len(group))
                drops = base - _scores(forward, copies, chunk_targets, len(group))
                for (top, left), drop in zip(group, drops.tolist(), strict=True):
                    total[top : top + win_h, left : left + win_w] += drop
                    count[top : top + win_h, left : left + win_w] += 1
            maps.append(total / count.clamp(min=1))
    return torch.stack(maps)


# --- Grad-CAM ----------------------------------------------------------------------


def _token_grid(values: torch.Tensor, grid: tuple[int, int] | None) -> torch.Tensor:
    """`(N, tokens, dim)` to `(N, dim, H, W)`, dropping a leading class token if present."""
    tokens = values.shape[1]
    if grid is None:
        for count in (tokens, tokens - 1):
            side = math.isqrt(max(count, 0))
            if side > 0 and side * side == count:
                grid = (side, side)
                break
        else:
            raise ValueError(f"cannot infer a square grid for {tokens} tokens; pass grid=(h, w)")
    rows, cols = grid
    if tokens == rows * cols + 1:
        values = values[:, 1:]
    elif tokens != rows * cols:
        raise ValueError(f"{tokens} tokens do not fit a {rows}x{cols} grid (plus class token)")
    return values.transpose(1, 2).reshape(values.shape[0], values.shape[2], rows, cols)


def grad_cam(
    model: torch.nn.Module,
    layer: torch.nn.Module | str,
    forward: Forward,
    inputs: torch.Tensor,
    targets: torch.Tensor | None = None,
    grid: tuple[int, int] | None = None,
    batch: int = 16,
) -> torch.Tensor:
    """Grad-CAM (Selvaraju et al. 2017): non-negative `(N, H, W)` map at the input's size.

    `layer` is a module or dotted name. Its output is `(N, C, h, w)`, or `(N, tokens, dim)`
    for transformers, in which case `grid` gives the token grid (square when None).
    """
    module = _resolve_layer(model, layer)
    x = _prep(inputs)
    if x.dim() < 3:
        raise ValueError("grad_cam needs inputs with spatial dimensions")
    height, width = x.shape[-2:]
    store: dict[str, torch.Tensor] = {}

    def hook(_module: torch.nn.Module, _args: Any, output: Any) -> None:
        store["act"] = output[0] if isinstance(output, (tuple, list)) else output

    maps = []
    with _eval_mode(forward, model, module):
        handle = module.register_forward_hook(hook)
        try:
            tg = _resolve_targets(forward, x, targets, batch)
            for start in _chunks(len(x), batch):
                store.clear()
                with torch.enable_grad():
                    leaf = x[start : start + batch].detach().clone().requires_grad_(True)
                    score = _select(forward(leaf), _slice(tg, start, start + batch))
                    act = store.get("act")
                    if act is None:
                        raise RuntimeError("the Grad-CAM layer was not run by forward")
                    (grad,) = torch.autograd.grad(score.sum(), act, allow_unused=True)
                act = act.detach()
                grad = torch.zeros_like(act) if grad is None else grad.detach()
                if act.dim() == 3:
                    act, grad = _token_grid(act, grid), _token_grid(grad, grid)
                elif act.dim() != 4:
                    raise ValueError(f"layer output must be 3-D or 4-D; got {tuple(act.shape)}")
                weights = grad.mean(dim=(2, 3), keepdim=True)
                cam = torch.relu((weights * act).sum(dim=1)).float().cpu()
                up = F.interpolate(
                    cam.unsqueeze(1), size=(height, width), mode="bilinear", align_corners=False
                )
                maps.append(up.squeeze(1))
        finally:
            handle.remove()
    return torch.cat(maps)


# --- attention rollout -----------------------------------------------------------------


def attention_rollout(
    attentions: list[torch.Tensor], add_residual: bool = True, head_fusion: str = "mean"
) -> torch.Tensor:
    """Attention rollout (Abnar & Zuidema 2020). `attentions` are `(N, heads, T, T)`, first first.

    Returns `(N, T, T)`. Rows are renormalised whenever heads are fused with max/min or the
    identity is added; mean-fused attention without residual is multiplied as given.
    """
    if not attentions:
        raise ValueError("attention_rollout needs at least one attention tensor")
    fusers = {"mean": lambda a: a.mean(dim=1), "max": lambda a: a.amax(dim=1)}
    fusers["min"] = lambda a: a.amin(dim=1)
    if head_fusion not in fusers:
        raise ValueError(f"head_fusion must be one of {sorted(fusers)}; got {head_fusion!r}")
    result = None
    for layer in attentions:
        att = fusers[head_fusion](layer.detach().float().cpu())
        if add_residual:
            att = att + torch.eye(att.shape[-1])
        if add_residual or head_fusion != "mean":
            att = att / att.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        result = att if result is None else torch.matmul(att, result)
    return result


# --- layer integrated gradients --------------------------------------------------------------


def layer_integrated_gradients(
    forward: Forward,
    layer: torch.nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor | None = None,
    baseline_inputs: torch.Tensor | None = None,
    steps: int = 32,
    batch: int = 16,
    *,
    model: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrated gradients with respect to the output of `layer` (for example `nn.Embedding`).

    A forward hook swaps the layer's output for a point on the path between its output for
    `baseline_inputs` (default: zeros like `inputs`) and for `inputs`. Returns attributions
    summed over the last dimension `(N, T)` and the completeness error `(N,)`.
    """
    x = inputs.detach()
    if baseline_inputs is None:
        base = torch.zeros_like(x)
    else:
        base = torch.broadcast_to(baseline_inputs.detach().to(x.device).to(x.dtype), x.shape)
    steps = max(1, int(steps))
    state: dict[str, torch.Tensor | None] = {"point": None, "value": None}

    def hook(_module: torch.nn.Module, _args: Any, output: torch.Tensor) -> torch.Tensor | None:
        if state["point"] is not None:
            return state["point"]
        state["value"] = output.detach()
        return None

    attributions, deltas = [], []
    with _eval_mode(forward, model, layer):
        handle = layer.register_forward_hook(hook)
        try:
            tg = _resolve_targets(forward, x, targets, batch)
            for i in range(len(x)):
                xi, bi, ti = x[i : i + 1], base[i : i + 1], _slice(tg, i, i + 1)
                state["point"] = None
                score_in = _scores(forward, xi, ti, 1)
                emb_in = state["value"]
                score_base = _scores(forward, bi, ti, 1)
                emb_base = state["value"]
                if emb_in is None or emb_base is None:
                    raise RuntimeError("the layer was not run by forward")
                diff = emb_in.float() - emb_base.float()
                total = torch.zeros_like(diff)
                for start in _chunks(steps, batch):
                    count = min(batch, steps - start)
                    k = torch.arange(start, start + count, device=diff.device, dtype=torch.float32)
                    alphas = ((k + 0.5) / steps).reshape(-1, *([1] * (diff.dim() - 1)))
                    repeated = xi.expand(count, *xi.shape[1:]).contiguous()
                    chunk_targets = None if ti is None else ti.expand(count)
                    with torch.enable_grad():
                        point = (emb_base.float() + alphas * diff).detach().requires_grad_(True)
                        state["point"] = point
                        score = _select(forward(repeated), chunk_targets)
                        (grad,) = torch.autograd.grad(score.sum(), point, allow_unused=True)
                    state["point"] = None
                    if grad is not None:
                        total = total + grad.detach().sum(dim=0, keepdim=True)
                attribution = (diff * (total / steps)).sum(dim=-1).cpu()
                gap = score_in - score_base
                attributions.append(attribution)
                deltas.append(attribution.sum() - gap.sum())
        finally:
            state["point"] = None
            handle.remove()
    return torch.cat(attributions), torch.stack(deltas)


# --- Shapley values against a background -----------------------------------------------------
#
# The three methods explain `f(x) - mean f(background)`: how far this input's score is from the
# score of typical inputs, shared out over the input's elements. Each returns
# `(values, delta, expected)` on the CPU. `expected[i]` is the mean score of the background for
# example i's target, and `delta[i]` is `sum(values[i]) - (f(x_i) - expected[i])`: zero when the
# values account for the whole difference, and the first thing to read before trusting them.


def _background(x: torch.Tensor, background: torch.Tensor, limit: int) -> torch.Tensor:
    if background is None or len(background) < 1 or int(limit) < 1:
        raise ValueError("SHAP needs at least one background example")
    if background.shape[1:] != x.shape[1:]:
        raise ValueError(
            f"background examples are {tuple(background.shape[1:])}, "
            f"inputs are {tuple(x.shape[1:])}"
        )
    # Spread over the batch, not its first few: a background is often ordered by kind.
    chosen = background[spread(len(background), int(limit))]
    return chosen.detach().to(device=x.device, dtype=x.dtype)


@torch.no_grad()
def _expected(
    forward: Forward, base: torch.Tensor, tg: torch.Tensor | None, count: int, batch: int
) -> torch.Tensor:
    """Each example's mean background score for its target, from one pass over the background."""
    parts: list[list[torch.Tensor]] = [[] for _ in range(count)]
    for s in _chunks(len(base), batch):
        chunk = base[s : s + batch]
        output = forward(chunk)
        # Read before the next call: a forward may reuse its output's memory.
        for i, part in enumerate(parts):
            target = None if tg is None else tg[i].expand(len(chunk))
            part.append(_select(output, target).detach().float().cpu())
    return torch.stack([torch.cat(part).mean() for part in parts])


def _shap_result(
    forward: Forward,
    x: torch.Tensor,
    expected: torch.Tensor,
    tg: torch.Tensor | None,
    values: list[torch.Tensor],
    batch: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    stacked = torch.stack([value.detach().float().cpu() for value in values])
    delta = stacked.flatten(1).sum(dim=1) - (_scores(forward, x, tg, batch) - expected)
    return stacked, delta, expected


def gradient_shap(
    forward: Forward,
    inputs: torch.Tensor,
    background: torch.Tensor,
    targets: torch.Tensor | None = None,
    *,
    samples: int = 128,
    batch: int = 16,
    seed: int = 0,
    max_background: int = 32,
    model: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expected gradients (Erion et al. 2021), the estimator behind GradientSHAP.

    For each input, the mean of `(x - b) * gradient at (b + a (x - b))` over `samples` draws of a
    background example `b` and a position `a` in [0, 1]. It is integrated gradients averaged over
    many baselines, so it needs no single reference input.

    `delta` is sampling error and falls with the square root of `samples`. A `delta` that stays
    when `samples` rises means the model jumps somewhere between a background example and the
    input, as with a hard threshold on the input: no path method adds up across a jump.
    """
    x = _prep(inputs)
    base = _background(x, background, max_background)
    samples, batch = max(1, int(samples)), max(1, int(batch))
    generator = torch.Generator().manual_seed(int(seed))
    values = []
    with _eval_mode(forward, model):
        tg = _resolve_targets(forward, x, targets, batch)
        for i in range(len(x)):
            xi = x[i]
            # Whole passes over the background in a fresh order use each example equally often,
            # which leaves less sampling error than independent draws.
            rounds = math.ceil(samples / len(base))
            # Cut to the number of samples: a last group of draws that is not full would
            # otherwise take more background examples than it has positions.
            order = torch.cat(
                [torch.randperm(len(base), generator=generator) for _ in range(rounds)]
            )[:samples]
            positions = torch.rand(samples, generator=generator)
            total = torch.zeros_like(xi)
            for start in _chunks(samples, batch):
                b = base[order[start : start + batch].to(base.device)]
                a = positions[start : start + batch].to(device=x.device, dtype=x.dtype)
                diff = xi - b
                points = b + a.reshape(-1, *([1] * xi.dim())) * diff
                chunk_targets = None if tg is None else tg[i].expand(len(b))
                total = total + (diff * _input_grad(forward, points, chunk_targets)).sum(dim=0)
            values.append(total / samples)
        expected = _expected(forward, base, tg, len(x), batch)
        return _shap_result(forward, x, expected, tg, values, batch)


def _regions(x: torch.Tensor, grid: int | tuple[int, int]) -> tuple[torch.Tensor, int]:
    """The region each element of one example belongs to, flattened, and the number of regions.

    Images are cut into a grid that all channels share. Anything else is one region per element.
    """
    if x.dim() in (3, 4):
        height, width = x.shape[-2:]
        rows, cols = (grid, grid) if isinstance(grid, int) else grid
        rows, cols = min(max(1, int(rows)), height), min(max(1, int(cols)), width)
        row = torch.arange(height) * rows // height
        col = torch.arange(width) * cols // width
        cells = row[:, None] * cols + col[None, :]
        return cells.expand(x.shape[1:]).reshape(-1), rows * cols
    size = x[0].numel()
    return torch.arange(size), size


def _coalitions(
    features: int, samples: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of 0/1 saying which regions keep the input's values, and the weight of each row."""
    if features <= 12 and 2**features - 2 <= samples:
        # Few enough regions to try every coalition: the answer is then exact.
        codes = torch.arange(1, 2**features - 1)
        masks = ((codes[:, None] >> torch.arange(features)) & 1).float()
        weights = torch.tensor(
            [
                (features - 1) / (math.comb(features, k) * k * (features - k))
                for k in masks.sum(dim=1).long().tolist()
            ]
        )
        return masks, weights
    if samples < features:
        raise ValueError(
            f"kernel_shap has {features} regions and {samples} samples; it needs at least as many "
            "samples as regions. Raise `samples` or use a coarser `grid`."
        )
    # Drawing the size of a coalition in proportion to the kernel's total weight for that size,
    # then its members at random, samples coalitions from the kernel itself, so every row counts
    # equally. Each coalition is paired with its complement, which halves the sampling error.
    sizes = torch.arange(1, features).float()
    chance = 1.0 / (sizes * (features - sizes))
    rows = []
    for _ in range(samples // 2):
        size = int(torch.multinomial(chance, 1, generator=generator)) + 1
        mask = torch.zeros(features)
        mask[torch.randperm(features, generator=generator)[:size]] = 1.0
        rows.extend((mask, 1.0 - mask))
    masks = torch.stack(rows)
    return masks, torch.ones(len(masks))


def kernel_shap(
    forward: Forward,
    inputs: torch.Tensor,
    background: torch.Tensor,
    targets: torch.Tensor | None = None,
    *,
    samples: int = 256,
    grid: int | tuple[int, int] = (6, 6),
    batch: int = 16,
    seed: int = 0,
    max_background: int = 8,
    model: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """KernelSHAP (Lundberg and Lee 2017): Shapley values from forward passes alone.

    An image is cut into `grid` regions; an input that is not an image has one region per
    element. For each of `samples` coalitions of regions, the regions outside it take the values
    of each background example in turn, and the scores are averaged. The values are the weighted
    least-squares fit to those scores, constrained to add up to `f(x) - expected`, so `delta` is
    zero by construction and says nothing here. With 12 regions or fewer and enough samples every
    coalition is tried and the values are exact for the regions.

    A region's value is spread evenly over its elements. The cost is
    `samples * len(background)` forward passes for each input, and no gradient is needed.
    """
    x = _prep(inputs)
    base = _background(x, background, max_background)
    batch = max(1, int(batch))
    cells, features = _regions(x, grid)
    generator = torch.Generator().manual_seed(int(seed))
    masks = weights = None
    if features > 1:
        masks, weights = _coalitions(features, max(1, int(samples)), generator)
    counts = torch.bincount(cells, minlength=features).float()
    per_pass = max(1, batch // len(base))
    values = []
    with _eval_mode(forward, model), torch.no_grad():
        tg = _resolve_targets(forward, x, targets, batch)
        background = _expected(forward, base, tg, len(x), batch)
        for i in range(len(x)):
            xi = x[i]
            ti = None if tg is None else tg[i]
            expected = background[i]
            gap = _scores(forward, xi[None], _slice(tg, i, i + 1), 1)[0] - expected
            if masks is None:
                phi = gap.reshape(1)
            else:
                diff = xi - base
                responses = []
                for start in _chunks(len(masks), per_pass):
                    keep = masks[start : start + per_pass][:, cells]
                    keep = keep.reshape(-1, 1, *xi.shape).to(device=x.device, dtype=x.dtype)
                    mixed = (base + keep * diff).reshape(-1, *xi.shape)
                    repeated = None if ti is None else ti.expand(len(mixed))
                    scores = _scores(forward, mixed, repeated, batch)
                    responses.append(scores.reshape(-1, len(base)).mean(dim=1) - expected)
                # The last region's value is whatever is left of the gap, which builds the
                # constraint into the fit: solve for the others, with that one substituted.
                design = (masks[:, :-1] - masks[:, -1:]).double()
                response = (torch.cat(responses) - masks[:, -1] * gap).double()
                root = weights.double().sqrt()
                solved = torch.linalg.lstsq(design * root[:, None], (response * root)[:, None])
                rest = solved.solution[:, 0].float()
                phi = torch.cat((rest, (gap - rest.sum()).reshape(1)))
            values.append((phi / counts)[cells].reshape(xi.shape))
        return _shap_result(forward, x, background, tg, values, batch)


def deep_shap(
    forward: Forward,
    inputs: torch.Tensor,
    background: torch.Tensor,
    targets: torch.Tensor | None = None,
    *,
    batch: int = 16,
    max_background: int = 32,
    model: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """DeepSHAP (Lundberg and Lee 2017), through Captum's `DeepLiftShap`.

    One backward pass per background example, with DeepLIFT's rules in place of the gradient at
    each activation. Captum has to find those activations as modules: a model that calls
    `torch.relu` or `F.relu` directly, or uses one activation module in two places, gets values
    that are not DeepSHAP, and `delta` is then far from zero.

    Raises `Skip` when Captum is not installed.
    """
    try:
        from captum.attr import DeepLiftShap
    except ImportError:
        raise Skip(
            "deep_shap needs the captum package, which is not installed in this environment; "
            "gradient_shap and kernel_shap need nothing"
        ) from None
    x = _prep(inputs)
    base = _background(x, background, max_background)
    if len(base) < 2:
        raise ValueError("deep_shap needs at least two background examples")
    batch = max(1, int(batch))

    class _Score(torch.nn.Module):
        """`forward` as a module, so that Captum can reach the model's layers through it."""

        def __init__(self, target: torch.Tensor | None) -> None:
            super().__init__()
            self.reachable = torch.nn.ModuleList(_find_modules(forward, model))
            self.target = target

        def forward(self, batch_inputs: torch.Tensor) -> torch.Tensor:
            target = None if self.target is None else self.target.expand(len(batch_inputs))
            return _select(forward(batch_inputs), target)

    values = []
    with _eval_mode(forward, model):
        tg = _resolve_targets(forward, x, targets, batch)
        with torch.enable_grad():
            for i in range(len(x)):
                explainer = DeepLiftShap(_Score(None if tg is None else tg[i]))
                values.append(explainer.attribute(x[i : i + 1].clone(), baselines=base)[0].detach())
        expected = _expected(forward, base, tg, len(x), batch)
        return _shap_result(forward, x, expected, tg, values, batch)


def _region_sums(values: torch.Tensor, cells: int = 8) -> list[list[list[float]]]:
    """The signed values of each image summed over a coarse grid, rows from the top.

    The overlays show where the values are large and lose their sign. This keeps it, in a few
    numbers: a positive cell raised the score above the background's, a negative one lowered
    it, and the cells of an image add up to the sum of its values.
    """
    signed = values if values.dim() == 3 else values.sum(dim=1)
    count, height, width = signed.shape
    rows, cols = min(cells, height), min(cells, width)
    row = torch.arange(height) * rows // height
    col = torch.arange(width) * cols // width
    cell = (row[:, None] * cols + col[None, :]).reshape(-1)
    sums = torch.zeros(count, rows * cols).index_add_(1, cell, signed.reshape(count, -1))
    return [
        [[round(v, 6) for v in line] for line in grid]
        for grid in sums.reshape(count, rows, cols).tolist()
    ]


_SHAP_METHODS: dict[str, Callable[..., Any]] = {
    "gradient_shap": gradient_shap,
    "kernel_shap": kernel_shap,
    "deep_shap": deep_shap,
}


# --- helpers for recording ------------------------------------------------------------------------


def to_heatmap(attributions: torch.Tensor) -> torch.Tensor:
    """`(N, C, H, W)` to `(N, H, W)` by summing absolute values over channels; `(N, H, W)` as is."""
    if attributions.dim() == 4:
        return attributions.abs().sum(dim=1)
    if attributions.dim() == 3:
        return attributions
    raise ValueError(f"expected (N, C, H, W) or (N, H, W); got {tuple(attributions.shape)}")


def _display_image(image: torch.Tensor) -> torch.Tensor:
    """One input as an image in [0, 1]: `(H, W)` grey or `(H, W, 3)` RGB."""
    image = image.detach().float().cpu()
    if image.dim() == 2:
        return normalize01(image)
    if image.shape[0] == 1:
        return normalize01(image[0])
    if image.shape[0] == 3:
        return normalize01(image).permute(1, 2, 0)
    return normalize01(image.mean(dim=0))


def _auto_scale(height: int, width: int) -> int:
    return max(1, min(16, math.ceil(140 / max(1, min(height, width)))))


_IMAGE_METHODS: dict[str, Callable[..., Any]] = {
    "saliency": saliency,
    "gradient_x_input": gradient_x_input,
    "integrated_gradients": integrated_gradients,
    "smoothgrad": smoothgrad,
    "occlusion": occlusion,
    "grad_cam": grad_cam,
    **_SHAP_METHODS,
}
_TITLES = {
    "gradient_shap": "GradientSHAP",
    "kernel_shap": "KernelSHAP",
    "deep_shap": "DeepSHAP",
    "saliency": "Saliency",
    "gradient_x_input": "Gradient x input",
    "integrated_gradients": "Integrated gradients",
    "smoothgrad": "SmoothGrad",
    "occlusion": "Occlusion",
    "grad_cam": "Grad-CAM",
}


def _options_for(function: Callable[..., Any], options: dict[str, Any]) -> dict[str, Any]:
    names = set(inspect.signature(function).parameters) - {
        "forward",
        "inputs",
        "targets",
        "model",
        "layer",
        "baseline",
        "background",
    }
    return {key: value for key, value in options.items() if key in names}


def _label(labels: list[str] | None, target: int | None) -> str | None:
    if labels is None or target is None or not 0 <= target < len(labels):
        return None
    return str(labels[target])


def attribute_images(
    sink: Sink | None,
    forward: Forward,
    inputs: torch.Tensor,
    targets: torch.Tensor | None = None,
    methods: tuple[str, ...] | list[str] = ("saliency", "integrated_gradients", "smoothgrad"),
    baseline: torch.Tensor | None = None,
    model: torch.nn.Module | None = None,
    cam_layer: torch.nn.Module | str | None = None,
    labels: list[str] | None = None,
    max_items: int = 8,
    image_scale: int | None = None,
    colormap: str = "viridis",
    background: torch.Tensor | None = None,
    **method_options: Any,
) -> list[dict[str, Any]]:
    """Attribute the first `max_items` images with each method and record one result per method.

    `inputs` is `(N, C, H, W)` or `(N, H, W)`. Method options (`steps`, `samples`, `noise`,
    `seed`, `window`, `stride`, `value`, `batch`, `grid`, `max_background`) go to the methods
    that take them. The SHAP methods need `background`, a batch of typical inputs.
    Returns the data dict of each result; with `sink=None` nothing is written.
    """
    if inputs.dim() not in (3, 4):
        raise ValueError(f"inputs must be (N, C, H, W) or (N, H, W); got {tuple(inputs.shape)}")
    chosen = [methods] if isinstance(methods, str) else list(methods)
    unknown = [m for m in chosen if m not in _IMAGE_METHODS]
    if unknown:
        raise ValueError(f"unknown attribution method(s) {unknown}; use {sorted(_IMAGE_METHODS)}")
    if "grad_cam" in chosen and (model is None or cam_layer is None):
        raise ValueError("grad_cam needs both `model` and `cam_layer`")
    if "occlusion" in chosen and inputs.dim() != 4:
        raise ValueError("occlusion needs (N, C, H, W) inputs")
    if background is None and any(m in _SHAP_METHODS for m in chosen):
        raise ValueError("the SHAP methods need `background`, a batch of typical inputs")
    colormap, color_note = _resolve_colormap(colormap)

    count = min(int(max_items), len(inputs))
    x = _prep(inputs[:count])
    given = None if targets is None else targets[:count].detach().to(x.device)
    if baseline is not None and baseline.dim() == inputs.dim() and baseline.shape[0] == len(inputs):
        baseline = baseline[:count]
    height, width = x.shape[-2:]
    scale = image_scale if image_scale is not None else _auto_scale(height, width)
    displays = [_display_image(x[i]) for i in range(count)]
    greys = [d if d.dim() == 2 else d.mean(dim=-1) for d in displays]
    results: list[dict[str, Any]] = []

    with _eval_mode(forward, model):
        tg = _resolve_targets(forward, x, given, 16)
        scores = _scores(forward, x, tg, 16).tolist()
        target_list: list[int | None] = [None] * count if tg is None else tg.cpu().tolist()
        for method in chosen:
            function = _IMAGE_METHODS[method]
            options = _options_for(function, method_options)
            delta = None
            per_item: list[dict[str, float]] = [{} for _ in range(count)]
            with timer() as clock:
                if method in _SHAP_METHODS:
                    raw, delta_values, expected = function(
                        forward, x, background, tg, model=model, **options
                    )
                    delta = float(delta_values.abs().mean())
                    regions = _region_sums(raw)
                    per_item = [
                        {
                            "background_score": float(expected[i]),
                            "completeness_delta": float(delta_values[i]),
                            "region_values": regions[i],
                        }
                        for i in range(count)
                    ]
                elif method == "grad_cam":
                    raw = grad_cam(model, cam_layer, forward, x, tg, **options)
                elif method == "integrated_gradients":
                    raw, delta_values = integrated_gradients(
                        forward, x, tg, baseline=baseline, model=model, **options
                    )
                    delta = float(delta_values.abs().mean())
                else:
                    raw = function(forward, x, tg, model=model, **options)
            heat = to_heatmap(raw)
            images: dict[str, torch.Tensor] = {}
            items = []
            for i in range(count):
                images[f"overlay-{i}"] = overlay(greys[i], normalize01(heat[i]), name=colormap)
                images[f"input-{i}"] = displays[i]
                items.append(
                    {
                        "index": i,
                        "target": target_list[i],
                        "score": float(scores[i]),
                        "label": _label(labels, target_list[i]),
                        "image_key": f"overlay-{i}",
                        "input_key": f"input-{i}",
                        **per_item[i],
                    }
                )
            data = {"method": method, "items": items, "completeness_delta": delta}
            if color_note:
                data["notes"] = [color_note]
            results.append(data)
            if sink is not None:
                sink.record(
                    "attribution",
                    f"attr-{method.replace('_', '-')}{sink.suffix()}",
                    data,
                    title=f"{_TITLES[method]} attribution",
                    params={"method": method, "max_items": count, "colormap": colormap, **options},
                    images=images,
                    seconds=clock.seconds,
                    image_scale=scale,
                )
    return results


def attribute_tokens(
    sink: Sink | None,
    forward: Forward,
    layer: torch.nn.Module,
    token_ids: torch.Tensor,
    tokens: list[list[str]] | None = None,
    targets: torch.Tensor | None = None,
    baseline_ids: torch.Tensor | None = None,
    labels: list[str] | None = None,
    max_items: int = 8,
    steps: int = 32,
    *,
    model: torch.nn.Module | None = None,
) -> list[dict[str, Any]]:
    """Integrated gradients at the embedding layer, recorded as one `token_attribution` result.

    Scores are signed and scaled per example so the largest magnitude is 1. Returns the items;
    with `sink=None` nothing is written.
    """
    count = min(int(max_items), len(token_ids))
    ids = token_ids[:count].detach()
    given = None if targets is None else targets[:count].detach().to(ids.device)
    base = baseline_ids
    if base is not None and base.dim() == ids.dim() and base.shape[0] == len(token_ids):
        base = base[:count]
    with timer() as clock, _eval_mode(forward, model, layer):
        tg = _resolve_targets(forward, ids, given, 16)
        attributions, deltas = layer_integrated_gradients(
            forward, layer, ids, tg, baseline_inputs=base, steps=steps, model=model
        )
        scores = _scores(forward, ids, tg, 16).tolist()
    target_list: list[int | None] = [None] * count if tg is None else tg.cpu().tolist()
    items = []
    for i in range(count):
        names = list(tokens[i]) if tokens is not None else [str(int(t)) for t in ids[i].tolist()]
        values = attributions[i][: len(names)].tolist()
        names = names[: len(values)]
        peak = max((abs(v) for v in values), default=0.0)
        values = [v / peak if peak > 0 else 0.0 for v in values]
        items.append(
            {
                "index": i,
                "tokens": names,
                "scores": values,
                "target": target_list[i],
                "score": float(scores[i]),
                "label": _label(labels, target_list[i]),
                "delta": float(deltas[i]),
            }
        )
    if sink is not None:
        sink.record(
            "token_attribution",
            f"attr-tokens{sink.suffix()}",
            {"method": "integrated_gradients", "items": items},
            title="Token attribution (integrated gradients)",
            params={"steps": steps, "max_items": count},
            seconds=clock.seconds,
        )
    return items


# --- entry points for `tt analyze` ---------------------------------------------------------------


def _run_attribution(ctx: Context, sink: Sink, options: dict[str, Any]) -> None:
    require(ctx, "forward", "inputs")
    inputs = to_device(ctx.inputs, ctx.device)
    if not hasattr(inputs, "dim") or inputs.dim() not in (3, 4):
        # A table, a volume, or the keyword inputs of a text model have no image to draw the
        # map on. The analysis does not apply, which is not a failure of the whole run.
        raise Skip("attribution records images: inputs must be (N, C, H, W) or (N, H, W)")
    targets = to_device(ctx.targets, ctx.device)
    baseline = to_device(ctx.baseline, ctx.device)
    methods = options.get("methods")
    if methods is None:
        methods = ["saliency", "integrated_gradients", "smoothgrad"]
        if ctx.cam_layer:
            methods.append("grad_cam")
        if options.get("occlusion") and inputs.dim() == 4:
            methods.append("occlusion")
    passed = {
        key: options[key]
        for key in ("steps", "samples", "noise", "window", "stride", "seed")
        if key in options
    }
    if ctx.extra.get("cam_grid") is not None:
        passed["grid"] = tuple(ctx.extra["cam_grid"])
    attribute_images(
        sink,
        ctx.forward,
        inputs,
        targets,
        methods=list(methods),
        baseline=baseline,
        model=ctx.model,
        cam_layer=ctx.cam_layer,
        labels=ctx.extra.get("class_names"),
        max_items=int(options.get("max_items", 8)),
        colormap=options.get("colormap", "viridis"),
        **passed,
    )


def _run_token_attribution(ctx: Context, sink: Sink, options: dict[str, Any]) -> None:
    require(ctx, "forward", "embedding_layer", "token_ids")
    layer = _resolve_layer(ctx.model, ctx.embedding_layer)
    attribute_tokens(
        sink,
        ctx.forward,
        layer,
        to_device(ctx.token_ids, ctx.device),
        tokens=ctx.tokens,
        targets=to_device(ctx.targets, ctx.device),
        labels=ctx.extra.get("class_names"),
        max_items=int(options.get("max_items", 8)),
        steps=int(options.get("steps", 32)),
        model=ctx.model,
    )


def _run_shap(method: str, ctx: Context, sink: Sink, options: dict[str, Any]) -> None:
    require(ctx, "forward", "inputs", "background")
    inputs = to_device(ctx.inputs, ctx.device)
    if not hasattr(inputs, "dim") or inputs.dim() not in (3, 4):
        raise Skip("the SHAP analyses record images: inputs must be (N, C, H, W) or (N, H, W)")
    attribute_images(
        sink,
        ctx.forward,
        inputs,
        to_device(ctx.targets, ctx.device),
        methods=[method],
        model=ctx.model,
        labels=ctx.extra.get("class_names"),
        max_items=int(options.get("max_items", 4 if method == "kernel_shap" else 8)),
        colormap=options.get("colormap", "viridis"),
        background=to_device(ctx.background, ctx.device),
        **_options_for(_SHAP_METHODS[method], options),
    )


ANALYSES: dict[str, Callable[[Context, Sink, dict], None]] = {
    "attribution": _run_attribution,
    "token_attribution": _run_token_attribution,
    **{name: functools.partial(_run_shap, name) for name in _SHAP_METHODS},
}
