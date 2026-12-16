"""Sharpness measures: top Hessian eigenvalue, Hessian trace, SAM sharpness.

- `hvp`: Hessian-vector product by double backward.
- `top_eigenvalue`: power iteration (finds the eigenvalue of largest magnitude,
  reported with its sign).
- `hessian_trace`: Hutchinson's estimator with Rademacher vectors.
- `sam_sharpness`: loss rise after one normalised gradient-ascent step of radius
  `rho` (Foret et al. 2021), first order only.

All of them run in eval mode, never leave the model changed (weights, buffers,
per-module mode, `requires_grad`, `.grad`), and only differentiate with respect
to parameters that require gradients. When `max_batches` is given, those batches
are drawn from the loader once and reused for every pass, so a shuffling loader
does not change the Hessian between iterations; without it the loader is
iterated afresh each time. Batch averages are weighted by batch size.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch

from . import Context, LossFn, Sink, batch_size, require, timer, to_device

__all__ = ["ANALYSES", "hessian_trace", "hvp", "sam_sharpness", "sharpness", "top_eigenvalue"]


def _trainable(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("the model has no parameters that require gradients")
    return params


@contextmanager
def _eval_mode(model: torch.nn.Module) -> Iterator[None]:
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in modes:
            module.training = training


def _prepare(loader: Iterable[Any], max_batches: int | None) -> Iterable[Any]:
    if max_batches is None:
        return loader
    return list(itertools.islice(iter(loader), max_batches))


def _stream(batches: Iterable[Any], device: Any) -> Iterator[tuple[Any, int]]:
    for batch in batches:
        batch = to_device(batch, device)
        yield batch, batch_size(batch) or 1


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(int(seed))


def _dot(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]) -> float:
    return float(torch.stack([(x * y).sum() for x, y in zip(a, b, strict=True)]).sum())


def _norm(a: Sequence[torch.Tensor]) -> float:
    return math.sqrt(max(_dot(a, a), 0.0))


def _gaussian_like(
    params: Sequence[torch.Tensor], generator: torch.Generator
) -> list[torch.Tensor]:
    return [
        torch.randn(p.shape, generator=generator, dtype=torch.float32).to(p.device, p.dtype)
        for p in params
    ]


def _rademacher_like(
    params: Sequence[torch.Tensor], generator: torch.Generator
) -> list[torch.Tensor]:
    return [
        (torch.randint(0, 2, tuple(p.shape), generator=generator).to(torch.float32) * 2 - 1).to(
            p.device, p.dtype
        )
        for p in params
    ]


def hvp(
    model: torch.nn.Module,
    loss_fn: LossFn,
    batch: Any,
    vector: Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    """Hessian-vector product for one batch (already on the device) by double backward.

    `vector` has one tensor per parameter that requires gradients, in
    `model.parameters()` order. The model's current mode is used as is. `.grad`
    is not touched.
    """
    params = _trainable(model)
    if len(vector) != len(params):
        raise ValueError(f"vector has {len(vector)} tensors, expected {len(params)}")
    with torch.enable_grad():
        loss = loss_fn(model, batch)
        grads = torch.autograd.grad(loss, params, create_graph=True, allow_unused=True)
        terms = [(g * v).sum() for g, v in zip(grads, vector, strict=True) if g is not None]
        if not terms or not any(t.requires_grad for t in terms):
            return [torch.zeros_like(p) for p in params]  # gradient does not depend on the weights
        dot = torch.stack(terms).sum()
        products = torch.autograd.grad(dot, params, allow_unused=True)
    return [
        torch.zeros_like(p) if h is None else h.detach()
        for p, h in zip(params, products, strict=True)
    ]


def _mean_hvp(
    model: torch.nn.Module,
    loss_fn: LossFn,
    batches: Iterable[Any],
    device: Any,
    vector: Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    params = _trainable(model)
    total = [torch.zeros_like(p) for p in params]
    weight = 0
    for batch, size in _stream(batches, device):
        for acc, h in zip(total, hvp(model, loss_fn, batch, vector), strict=True):
            acc.add_(h, alpha=size)
        weight += size
    if not weight:
        raise ValueError("the loader yielded no batches")
    return [acc / weight for acc in total]


def top_eigenvalue(
    model: torch.nn.Module,
    loss_fn: LossFn,
    loader: Iterable[Any],
    device: Any,
    iterations: int = 20,
    tol: float = 1e-3,
    max_batches: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Largest-magnitude Hessian eigenvalue (signed), by power iteration on the mean Hessian.

    Stops when the relative change of the Rayleigh quotient falls below `tol` and the
    Hessian maps the vector onto itself to within `2 * sqrt(tol)`. The second test is what
    makes the value an eigenvalue: between two eigenvalues of equal size and opposite sign
    the vector swings for ever while the quotient stands still at a value that is neither.
    Then `converged` is false. Returns `{"top_eigenvalue", "iterations", "converged"}`.
    """
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    params = _trainable(model)
    with _eval_mode(model):
        batches = _prepare(loader, max_batches)
        vector = _gaussian_like(params, _generator(seed))
        norm = _norm(vector)
        vector = [v / max(norm, 1e-30) for v in vector]
        eigenvalue, previous, converged, used = 0.0, None, False, 0
        for used in range(1, iterations + 1):  # noqa: B007 - `used` is reported
            product = _mean_hvp(model, loss_fn, batches, device, vector)
            eigenvalue = _dot(vector, product)
            product_norm = _norm(product)
            if product_norm < 1e-30:
                eigenvalue, converged = 0.0, True
                break
            scale = max(abs(eigenvalue), 1e-12)
            if previous is not None and abs(eigenvalue - previous) <= tol * scale:
                residual = _norm([h - eigenvalue * v for h, v in zip(product, vector, strict=True)])
                if residual <= 2.0 * math.sqrt(tol) * scale:
                    converged = True
                    break
            previous = eigenvalue
            vector = [h / product_norm for h in product]
    return {"top_eigenvalue": eigenvalue, "iterations": used, "converged": converged}


def hessian_trace(
    model: torch.nn.Module,
    loss_fn: LossFn,
    loader: Iterable[Any],
    device: Any,
    samples: int = 10,
    max_batches: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Hutchinson's trace estimate with Rademacher vectors.

    Returns `{"trace", "trace_std"}`; `trace_std` is the standard error of the
    reported mean (sample std of the per-vector estimates over sqrt(samples)),
    0 when `samples` is 1.
    """
    if samples < 1:
        raise ValueError("samples must be at least 1")
    params = _trainable(model)
    generator = _generator(seed)
    estimates = []
    with _eval_mode(model):
        batches = _prepare(loader, max_batches)
        for _ in range(samples):
            vector = _rademacher_like(params, generator)
            product = _mean_hvp(model, loss_fn, batches, device, vector)
            estimates.append(_dot(vector, product))
    mean = sum(estimates) / samples
    if samples > 1:
        variance = sum((e - mean) ** 2 for e in estimates) / (samples - 1)
        error = math.sqrt(variance / samples)
    else:
        error = 0.0
    return {"trace": mean, "trace_std": error}


def sam_sharpness(
    model: torch.nn.Module,
    loss_fn: LossFn,
    loader: Iterable[Any],
    device: Any,
    rho: float = 0.05,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Mean over batches of `loss(w + rho * g / |g|) - loss(w)` (first order; Foret et al. 2021).

    Returns `{"sam_sharpness", "rho", "loss"}` where `loss` is the mean unperturbed loss.
    """
    params = _trainable(model)
    total_gap, total_loss, weight = 0.0, 0.0, 0
    with _eval_mode(model):
        for batch, size in _stream(_prepare(loader, max_batches), device):
            with torch.enable_grad():
                loss = loss_fn(model, batch)
                grads = torch.autograd.grad(loss, params, allow_unused=True)
            grads = [
                torch.zeros_like(p) if g is None else g.detach()
                for p, g in zip(params, grads, strict=True)
            ]
            grad_norm = torch.sqrt(torch.stack([g.pow(2).sum() for g in grads]).sum())
            scale = rho / (grad_norm + 1e-12)
            backup = [p.detach().clone() for p in params]
            try:
                with torch.no_grad():
                    for p, original, g in zip(params, backup, grads, strict=True):
                        p.copy_(original + scale * g)
                    perturbed = float(loss_fn(model, batch))
            finally:
                with torch.no_grad():
                    for p, original in zip(params, backup, strict=True):
                        p.copy_(original)
            before = float(loss.detach())
            total_gap += (perturbed - before) * size
            total_loss += before * size
            weight += size
    if not weight:
        raise ValueError("the loader yielded no batches")
    return {"sam_sharpness": total_gap / weight, "rho": rho, "loss": total_loss / weight}


def _first_line(error: Exception) -> str:
    text = str(error).strip()
    line = text.splitlines()[0] if text else ""
    return f"{type(error).__name__}: {line}" if line else type(error).__name__


def sharpness(
    sink: Sink | None,
    model: torch.nn.Module,
    loss_fn: LossFn,
    loader: Iterable[Any],
    device: Any,
    rho: float = 0.05,
    power_iterations: int = 20,
    trace_samples: int = 10,
    max_batches: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Top eigenvalue, Hessian trace and SAM sharpness, recorded as kind "sharpness".

    If the Hessian-based parts raise `RuntimeError` or `NotImplementedError`
    (a backend that cannot differentiate twice), those fields are None,
    `double_backward` is False, a note carries the error's first line, and the
    first-order SAM sharpness is still computed.
    """
    notes: list[str] = []
    double_backward = True
    eigen: dict[str, Any] = {}
    trace: dict[str, Any] = {}
    with timer() as clock:
        try:
            eigen = top_eigenvalue(
                model,
                loss_fn,
                loader,
                device,
                iterations=power_iterations,
                max_batches=max_batches,
                seed=seed,
            )
        except (RuntimeError, NotImplementedError) as error:
            double_backward = False
            notes.append(f"top eigenvalue unavailable: {_first_line(error)}")
        try:
            trace = hessian_trace(
                model,
                loss_fn,
                loader,
                device,
                samples=trace_samples,
                max_batches=max_batches,
                seed=seed,
            )
        except (RuntimeError, NotImplementedError) as error:
            double_backward = False
            notes.append(f"Hessian trace unavailable: {_first_line(error)}")
        sam = sam_sharpness(model, loss_fn, loader, device, rho=rho, max_batches=max_batches)
    data = {
        "loss": sam["loss"],
        "top_eigenvalue": eigen.get("top_eigenvalue"),
        "top_eigenvalue_converged": eigen.get("converged"),
        "power_iterations": eigen.get("iterations"),
        "trace": trace.get("trace"),
        "trace_std": trace.get("trace_std"),
        "sam_sharpness": sam["sam_sharpness"],
        "rho": rho,
        "parameters": sum(p.numel() for p in model.parameters()),
        "double_backward": double_backward,
        "notes": notes,
    }
    if sink is not None:
        step = sink.step
        sink.record(
            "sharpness",
            f"sharpness{sink.suffix()}",
            data,
            title=f"Sharpness at step {step}" if step is not None else "Sharpness",
            params={
                "rho": rho,
                "power_iterations": power_iterations,
                "trace_samples": trace_samples,
                "max_batches": max_batches,
                "seed": seed,
            },
            seconds=clock.seconds,
        )
    return data


def _run_sharpness(ctx: Context, sink: Sink, options: dict[str, Any]) -> None:
    require(ctx, "loss_fn", "loader")
    sharpness(
        sink,
        ctx.model,
        ctx.loss_fn,
        ctx.loader,
        ctx.device,
        rho=float(options.get("rho", 0.05)),
        power_iterations=int(options.get("power_iterations", 20)),
        trace_samples=int(options.get("trace_samples", 10)),
        max_batches=options.get("max_batches", 4),
        seed=int(options.get("seed", 0)),
    )


ANALYSES: dict[str, Callable[[Context, Sink, dict], None]] = {"sharpness": _run_sharpness}
