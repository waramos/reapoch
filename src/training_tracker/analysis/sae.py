"""Small sparse autoencoders trained on a bounded sample of layer activations."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Iterable
from typing import Any

import torch

from .._util import private_mkdir, safe_join
from ..store.analysis import unique_name
from . import Context, Sink, Skip, require, timer, to_device
from . import blocks as b
from .hooks import capture, intervene, preserved, unit_axis
from .units import _batches, _images, _inputs, _name, _score


def _rows(values: torch.Tensor) -> torch.Tensor:
    return values.movedim(unit_axis(values), -1).reshape(-1, values.shape[unit_axis(values)])


class _Dictionary(torch.nn.Module):
    def __init__(self, directions: torch.Tensor, mode: str, k: int):
        super().__init__()
        self.decoder = torch.nn.Parameter(directions.clone())
        self.encoder = torch.nn.Parameter(directions.clone())
        self.encoder_bias = torch.nn.Parameter(torch.zeros(directions.shape[1]))
        self.decoder_bias = torch.nn.Parameter(torch.zeros(directions.shape[0]))
        self.mode, self.k = mode, k

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        codes = torch.relu((values - self.decoder_bias) @ self.encoder + self.encoder_bias)
        if self.mode == "topk":
            # Sorting is a CPU operation even when the autoencoder trains on an accelerator.
            indices = (
                codes.detach().cpu().argsort(dim=-1, descending=True, stable=True)[:, : self.k]
            )
            mask = torch.zeros(codes.shape, dtype=codes.dtype, device="cpu")
            mask.scatter_(1, indices, 1)
            codes = codes * mask.to(codes.device)
        return codes

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        codes = self.encode(values)
        return codes @ self.decoder.T + self.decoder_bias, codes

    def normalize(self) -> None:
        with torch.no_grad():
            weights = self.decoder.detach().cpu()
            norms = weights.norm(dim=0, keepdim=True)
            # A zero column is given a deterministic axis so unit norm always holds.
            for index in torch.where(norms[0] < 1e-12)[0].tolist():
                weights[:, index] = 0
                weights[index % weights.shape[0], index] = 1
            weights = weights / weights.norm(dim=0, keepdim=True)
            self.decoder.copy_(weights.to(self.decoder.device))


def _initial_directions(values: torch.Tensor, features: int, generator) -> torch.Tensor:
    """Choose diverse data directions without allocating a samples-by-samples matrix."""
    norms = values.norm(dim=1)
    candidates = values[norms > 1e-8]
    if not len(candidates):
        candidates = torch.eye(values.shape[1])
    candidates = candidates / candidates.norm(dim=1, keepdim=True).clamp(min=1e-8)
    index = int(torch.randint(len(candidates), (1,), generator=generator))
    directions, similarity = [], torch.zeros(len(candidates))
    for feature in range(features):
        direction = candidates[index]
        if feature and float((1 - similarity).max()) < 1e-6:
            direction = torch.randn(values.shape[1], generator=generator)
            direction = direction / direction.norm().clamp(min=1e-8)
        directions.append(direction)
        similarity = torch.maximum(similarity, candidates @ direction)
        index = int((1 - similarity).argmax())
    return torch.stack(directions, dim=1)


def _train(values, features, k, mode, steps, batch_size, learning_rate, l1, seed, device, deadline):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    dictionary = _Dictionary(_initial_directions(values, features, generator), mode, k).to(device)
    optimizer = torch.optim.Adam(dictionary.parameters(), lr=learning_rate, foreach=False)
    completed = 0
    for index in range(steps):
        if time.perf_counter() >= deadline:
            break
        indices = torch.randperm(len(values), generator=generator)[:batch_size]
        batch = values[indices].to(device)
        reconstructed, codes = dictionary(batch)
        error = (reconstructed.cpu() - batch.cpu()).square().mean()
        penalty = l1 * codes.cpu().abs().mean() if mode == "l1" else 0
        optimizer.zero_grad(set_to_none=True)
        (error + penalty).backward()
        optimizer.step()
        dictionary.normalize()
        completed = index + 1
    dictionary.normalize()
    return dictionary, completed


def sparse_autoencoder(
    sink: Sink | None,
    model: torch.nn.Module,
    loader: Iterable,
    layer: str,
    device: Any = "cpu",
    loss_fn: Callable | None = None,
    metric: Callable | None = None,
    features: int | None = None,
    k: int = 4,
    mode: str = "topk",
    l1: float = 0.01,
    steps: int = 200,
    max_seconds: float = 30.0,
    batch_size: int = 128,
    learning_rate: float = 0.01,
    max_batches: int = 4,
    max_samples: int = 256,
    max_activations: int = 2048,
    max_features: int = 128,
    top_features: int = 8,
    top_k: int = 5,
    dense_threshold: float = 0.5,
    seed: int = 0,
    render: Callable | None = None,
) -> dict:
    """Fit a sparse dictionary and measure what replacing the layer by it changes.

    One training example is a position's vector of units, without spatial or
    token averaging. Top examples use each feature's mean activation over an
    input's positions. Only dictionary weights, never training activations,
    are saved as a reusable artifact.
    """
    if mode not in ("topk", "l1"):
        raise ValueError("mode must be topk or l1")
    if loss_fn is None and metric is None:
        raise ValueError("sparse_autoencoder needs loss_fn or metric")
    if (
        not 1 <= max_features <= 400
        or not 1 <= top_features <= 40
        or not 1 <= top_k <= 10
        or top_features * top_k > 400
        or not 1 <= steps <= 10000
        or max_seconds <= 0
        or max_activations < 1
        or batch_size < 1
        or learning_rate <= 0
        or l1 < 0
        or not 0 < dense_threshold <= 1
        or k < 1
        or (features is not None and features < 1)
        or not all(math.isfinite(value) for value in (max_seconds, learning_rate, l1))
    ):
        raise ValueError("invalid autoencoder limits or training settings")
    notes = []
    with timer() as clock:
        batches, capped = _batches(loader, max_batches, max_samples)
        activations, images_per_batch, axis, count = [], [], None, 0
        with preserved(model), torch.no_grad(), capture(model, [layer], to_cpu=True) as seen:
            for batch in batches:
                seen.clear()
                model(to_device(_inputs(batch), device))
                if layer not in seen:
                    raise ValueError("the selected layer did not run")
                output = seen[layer]
                axis = unit_axis(output)
                if not output.numel():
                    raise ValueError("layer activations must have nonempty positions and units")
                values = _rows(output).float()
                if count < max_activations:
                    selected = values[: max_activations - count]
                    activations.append(selected)
                    count += len(selected)
                images_per_batch.append(_images(_inputs(batch), render))
        values = torch.cat(activations)
        if not torch.isfinite(values).all():
            raise ValueError("layer activations must be finite")
        width = values.shape[1]
        requested = features if features is not None else width * 2
        feature_count = min(requested, max_features)
        k = min(k, feature_count)
        deadline = time.perf_counter() + max_seconds
        training = (values, feature_count, k, mode, steps, batch_size, learning_rate, l1, seed)
        try:
            dictionary, completed = _train(*training, device, deadline)
        except (RuntimeError, NotImplementedError):
            if str(device) == "cpu" or getattr(device, "type", None) == "cpu":
                raise
            dictionary, completed = _train(*training, "cpu", deadline)
            notes.append("The autoencoder trained on CPU after a device operation failed.")
        # Statistics and reconstruction of captured activations are CPU-only.
        dictionary = dictionary.cpu().eval()
        with torch.no_grad():
            reconstructed, codes = dictionary(values)
            variance = float((values - values.mean(dim=0)).square().mean())
            mse = float((values - reconstructed).square().mean())
            fvu = mse / variance if variance > 1e-12 else None
            frequency = (codes > 1e-8).float().mean(dim=0)
            active = float((codes > 1e-8).float().sum(dim=1).mean())
            dead = int((frequency == 0).sum())
            dense = int((frequency >= dense_threshold).sum())
            per_example = []
            with preserved(model), capture(model, [layer], to_cpu=True) as seen:
                for batch in batches:
                    seen.clear()
                    model(to_device(_inputs(batch), device))
                    if layer not in seen:
                        raise ValueError("the selected layer did not run")
                    output = seen[layer]
                    codes_for_batch = dictionary.encode(_rows(output).float())
                    per_example.append(
                        codes_for_batch.reshape(output.shape[0], -1, feature_count).mean(dim=1)
                    )
            examples = torch.cat(per_example)
            baseline = _score_preserved(model, batches, device, loss_fn, metric)

            def edit(output):
                moved = output.detach().cpu().movedim(unit_axis(output), -1)
                result, _ = dictionary(moved.reshape(-1, width).float())
                result = result.reshape(moved.shape).movedim(-1, unit_axis(output))
                return result.to(device=output.device, dtype=output.dtype)

            with preserved(model), intervene(model, {layer: edit}):
                replaced = _score(model, batches, device, loss_fn, metric)
        if fvu is None:
            notes.append("Variance is zero; the fraction of variance unexplained is undefined.")
        selected = (
            examples.mean(dim=0).argsort(descending=True, stable=True)[:top_features].tolist()
        )
        images = {}
        view = (
            torch.cat(images_per_batch)
            if all(image is not None for image in images_per_batch)
            else None
        )
        rows, groups, alignment = [], [], []
        decoder = dictionary.decoder.detach()
        for feature in selected:
            unit = int(decoder[:, feature].abs().argmax())
            alignment.append(
                [
                    feature,
                    f"unit {unit} of layer {layer}",
                    float(decoder[unit, feature].abs()),
                    float(frequency[feature]),
                ]
            )
            order = examples[:, feature].argsort(descending=True, stable=True)[:top_k].tolist()
            items = []
            for index in order:
                score = float(examples[index, feature])
                rows.append([feature, index, score])
                if view is not None:
                    key = f"feature-{feature}-example-{index}"
                    images[key] = view[index]
                    items.append({"image_key": key, "caption": f"example {index}: {score:.4g}"})
            if items:
                groups.append({"title": f"Feature {feature}", "items": items})
        if view is None:
            notes.append("Inputs cannot be shown as images.")
        name = _name("sparse-autoencoder", layer, sink)
        artifact = None
        if sink is not None:
            name = unique_name(sink.run_dir, name)
            artifact = f"artifacts/analysis/{name}/dictionary.pt"
            target = safe_join(sink.run_dir, artifact)
            if target is None:
                raise ValueError("the dictionary artifact must stay inside the run")
            private_mkdir(target.parent)
            temporary = target.with_suffix(".tmp")
            try:
                torch.save(
                    {
                        "state_dict": dictionary.state_dict(),
                        "mode": mode,
                        "k": k,
                        "layer": layer,
                        "unit_axis": axis,
                        "features": feature_count,
                        "width": width,
                    },
                    temporary,
                )
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        notes.append(
            f"Dictionary saved at {artifact}."
            if artifact is not None
            else "No dictionary was saved because no sink was supplied."
        )
        quantity = "metric" if metric is not None else "loss"
        fraction = f"{fvu:.4g}" if fvu is not None else "undefined"
        summary = (
            f"The {feature_count}-feature dictionary leaves {fraction} of sampled "
            "activation variance "
            f"unexplained, using {active:.3g} active features on average. Replacing the layer "
            f"changes {quantity} by {replaced - baseline:.4g}."
        )
        if capped or count >= max_activations or requested > max_features or completed < steps:
            summary += (
                f" Limits: {max_batches} batches, {max_samples} examples, "
                f"{max_activations} activation vectors, {max_features} features, "
                f"{steps} steps or {max_seconds:g} seconds; trained {completed} steps."
            )
        blocks = [
            b.tiles(
                [
                    {"label": "Fraction of variance unexplained", "value": fvu},
                    {"label": "Mean squared reconstruction error", "value": mse},
                    {"label": "Average active features", "value": active},
                    {"label": "Dead features", "value": dead},
                    {"label": "Dense features", "value": dense},
                    {"label": f"Original {quantity}", "value": baseline},
                    {"label": f"Reconstructed {quantity}", "value": replaced},
                    {"label": f"Change in {quantity}", "value": replaced - baseline},
                    {"label": "Training steps", "value": completed},
                ]
            ),
            b.table(
                ["Feature", "Closest unit", "Absolute cosine similarity", "Active fraction"],
                alignment,
                title="Alignment with individual units",
            ),
            b.table(["Feature", "Example index", "Activation"], rows, title="Top examples"),
        ]
        if groups:
            blocks.append(b.gallery(groups))
        blocks.extend(b.text(note) for note in notes)
    return b.report(
        sink,
        name,
        f"Sparse features: {layer}",
        summary,
        blocks,
        params={
            "layer": layer,
            "features": feature_count,
            "k": k,
            "mode": mode,
            "l1": l1,
            "steps": steps,
            "max_seconds": max_seconds,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "max_batches": max_batches,
            "max_samples": max_samples,
            "max_activations": max_activations,
            "max_features": max_features,
            "top_features": top_features,
            "top_k": top_k,
            "dense_threshold": dense_threshold,
            "seed": seed,
            "artifact": artifact,
        },
        images=images,
        seconds=clock.seconds,
    )


def _score_preserved(model, batches, device, loss_fn, metric):
    with preserved(model):
        return _score(model, batches, device, loss_fn, metric)


def _run(ctx: Context, sink: Sink, options: dict) -> None:
    require(ctx, "layers", "loader")
    if ctx.loss_fn is None and ctx.metric is None:
        raise Skip("needs loss_fn or metric in the analysis context")
    allowed = {
        "features",
        "k",
        "mode",
        "l1",
        "steps",
        "max_seconds",
        "batch_size",
        "learning_rate",
        "max_batches",
        "max_samples",
        "max_activations",
        "max_features",
        "top_features",
        "top_k",
        "dense_threshold",
        "seed",
    }
    settings = {key: value for key, value in options.items() if key in allowed}
    max_layers = int(options.get("max_layers", 1))
    if max_layers < 1:
        raise ValueError("max_layers must be positive")
    for layer in ctx.layers[:max_layers]:
        sparse_autoencoder(
            sink,
            ctx.model,
            ctx.loader,
            layer,
            ctx.device,
            loss_fn=ctx.loss_fn,
            metric=ctx.metric,
            render=ctx.render,
            **settings,
        )


ANALYSES: dict[str, Callable[[Context, Sink, dict], None]] = {"sparse_autoencoder": _run}
