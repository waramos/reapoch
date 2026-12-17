"""Ready-made analysis specs for common tasks.

A spec file has one function, `build(request)`, that returns a `Context`. That is the whole
contract, and a `Context` written by hand is always possible. For the common tasks these
factories fill it in from the three things only the project knows: the model, some held-out
data, and the loss.

    # analysis_spec.py
    from training_tracker.analysis import spec

    def build(request):
        model = MyNet(**request.config.model)
        return spec.classification(request, model, images, labels)

A factory loads the checkpoint's weights into the model, puts it on the device, and chooses
the examples to explain, the background they are compared with, the layers to read and the
number an intervention is judged by. Every choice can be replaced: any field of `Context`
may be given by name and wins over the factory's. What was chosen is written in words into
`Context.about`, which is stored with each result, so a result says what it measured.

The data is a tensor of inputs and a tensor of targets that fit in memory. A few hundred
held-out examples are plenty: the analyses read a few batches each.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from . import Context
from .activations import spread

__all__ = ["classification", "default_layers", "regression", "segmentation", "supervised"]

Loss = Callable[[Any, torch.Tensor], torch.Tensor]


def default_layers(model: torch.nn.Module, limit: int = 8) -> list[str]:
    """The model's main blocks, by name: its direct children that have weights.

    A model that only wraps another (one child) is looked into. With more than `limit`
    blocks, that many are taken, spread evenly from the first to the last.
    """
    prefix = ""
    children = list(model.named_children())
    while len(children) == 1 and list(children[0][1].named_children()):
        prefix += children[0][0] + "."
        children = list(children[0][1].named_children())
    names = [
        prefix + name
        for name, child in children
        if any(True for _ in child.parameters())  # a block with nothing to learn says little
    ]
    return [names[index] for index in spread(len(names), limit)]


def _last_wide_conv(model: torch.nn.Module) -> str | None:
    """The last convolution with more than one output channel, for Grad-CAM."""
    found = None
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.conv._ConvNd) and module.out_channels > 1:
            found = name
    return found


def _check_layers(model: torch.nn.Module, layers: list[Any], cam_layer: Any) -> None:
    """Refuse a layer given by name that the model has no module for.

    A misspelt name would otherwise pass here and stop each analysis that reads it. Names
    are looked up as the analyses look them up: a layer may end in `:KEY` to pick an entry
    of its output, and Grad-CAM's layer may be a module, or empty for no Grad-CAM.
    """
    modules = dict(model.named_modules())

    def refused(field: str, wrong: list[Any]) -> ValueError:
        some = ", ".join([name for name in modules if name][:8]) or "none"
        return ValueError(
            f"{field}: the model has no layer named {', '.join(map(repr, wrong))}. "
            f"Some of its layers: {some}"
        )

    missing = [n for n in layers if isinstance(n, str) and n.partition(":")[0] not in modules]
    if missing:
        raise refused("layers", missing)
    named = isinstance(cam_layer, str) and cam_layer in modules
    if cam_layer and not named and not isinstance(cam_layer, torch.nn.Module):
        raise refused("cam_layer", [cam_layer])


def _load(request: Any, model: torch.nn.Module) -> str:
    """Put the checkpoint's weights into the model. Returns a sentence saying which."""
    state = getattr(request, "state", None)
    if state is None:
        return "as constructed: the run has no checkpoint"
    weights = state.get("model") if isinstance(state, dict) else None
    if not isinstance(weights, dict):
        raise ValueError(
            "the checkpoint has no 'model' entry to load. Load the weights in the spec and "
            "pass load=False"
        )
    model.load_state_dict(weights)
    step = getattr(request, "step", None)
    return f"checkpoint {getattr(request, 'checkpoint', None)}" + (
        f" (step {step})" if step is not None else ""
    )


def _by_group(groups: torch.Tensor | None, count: int, total: int) -> list[int]:
    """`count` example indices: evenly spread, or in turn from each group when there are groups."""
    count = min(count, total)
    if groups is None:
        return spread(total, count)
    members = [torch.nonzero(groups == value).flatten().tolist() for value in groups.unique()]
    chosen: list[int] = []
    position = 0
    while len(chosen) < count and any(position < len(group) for group in members):
        for group in members:
            if position < len(group) and len(chosen) < count:
                chosen.append(group[position])
        position += 1
    return sorted(chosen)


def _batches(*tensors: torch.Tensor, size: int) -> list[tuple[torch.Tensor, ...]]:
    return [tuple(t[i : i + size] for t in tensors) for i in range(0, len(tensors[0]), size)]


def supervised(
    request: Any,
    model: torch.nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss: Loss,
    task: str = "supervised",
    forward: Callable[[torch.Tensor], torch.Tensor] | None = None,
    explains: str = "the model's output",
    metric: Callable[..., torch.Tensor] | None = None,
    judged_by: str | None = None,
    groups: torch.Tensor | None = None,
    group_names: Sequence[str] | None = None,
    example_targets: bool = False,
    layers: Sequence[str] | None = None,
    examples: int = 8,
    background: int | torch.Tensor | None = 16,
    batch_size: int = 32,
    corrupt: Callable[[torch.Tensor], torch.Tensor] | None = None,
    contrast: tuple[int, int] | None = None,
    load: bool = True,
    **fields: Any,
) -> Context:
    """A `Context` for a model trained on `(inputs, targets)` with `loss(outputs, targets)`.

    The task factories below call this with their own defaults; call it directly for a
    supervised task they do not cover.

    - `forward` is what attribution explains, one row for each example: by default the model's
      output. `explains` says it in words.
    - `metric` judges an intervention from the output and optionally its batch, with one
      value for each example. `judged_by` says it in words.
    - `groups` is one integer for each example (a class, a kind of image). Probes learn to tell
      the groups apart, and the examples are taken from each group in turn.
    - `example_targets` gives attribution the examples' targets as the class to explain.
    - `background` is how many of the other examples the SHAP analyses compare with. A batch
      of inputs, or None, is the `Context` field of that name instead, as any field may be.
    - `corrupt(examples)` returns the examples damaged in the way patching should undo.
    - `contrast` is two group values; steering uses the direction from the second to the first.
    """
    if len(inputs) != len(targets):
        raise ValueError(f"{len(inputs)} inputs but {len(targets)} targets")
    if len(inputs) < 2:
        raise ValueError("an analysis spec needs at least two examples")
    if groups is not None and len(groups) != len(inputs):
        raise ValueError(f"{len(inputs)} inputs but {len(groups)} group labels")
    device = request.device
    weights = _load(request, model) if load else "loaded by the spec"
    model.to(device).eval()

    chosen = _by_group(groups, examples, len(inputs))
    # A number held in a tensor is still a count.
    if background is None or (isinstance(background, torch.Tensor) and background.dim() > 0):
        typical = background
        typical_said = (
            "none" if background is None else f"{len(background)} examples given by the spec"
        )
    else:
        taken = set(chosen)
        rest = [index for index in range(len(inputs)) if index not in taken]
        others = [rest[index] for index in spread(len(rest), int(background))]
        typical = inputs[others] if others else None
        typical_said = f"{len(others)} other examples, spread evenly"
    picked = inputs[chosen]
    if layers is None:
        names = default_layers(model)
    else:
        # A name given alone is one layer, not a list of its letters.
        names = [layers] if isinstance(layers, str) else list(layers)
    # The factory's own choices are names the model has; the caller's are looked up.
    _check_layers(model, [] if layers is None else names, fields.get("cam_layer"))

    def loss_fn(model: torch.nn.Module, batch: Any) -> torch.Tensor:
        x, y = batch
        return loss(model(x), y)

    about = {
        "task": task,
        "weights": weights,
        "data": f"{len(inputs)} examples in batches of {batch_size}",
        "loss": getattr(loss, "__name__", type(loss).__name__),
        "examples": f"{len(chosen)} examples"
        + (", taken from each group in turn" if groups is not None else ", spread evenly"),
        "background": typical_said,
        "attribution explains": explains,
        "interventions are judged by": judged_by
        or ("the explained score of each example's target" if example_targets else "the loss"),
        "layers": ", ".join(names) or "none",
    }
    made: dict[str, Any] = {
        "model": model,
        "device": device,
        "loss_fn": loss_fn,
        "loader": _batches(inputs, targets, size=batch_size),
        "forward": forward or model,
        "inputs": picked,
        "targets": targets[chosen] if example_targets or task == "segmentation" else None,
        "intervention_targets": targets[chosen],
        "background": typical,
        "metric": metric,
        "layers": names,
        "cam_layer": _last_wide_conv(model),
        "clean_inputs": picked,
    }
    if groups is not None:
        made["labelled_loader"] = _batches(inputs, groups, size=batch_size)
        about["probes tell apart"] = (
            ", ".join(map(str, group_names)) if group_names else f"{len(groups.unique())} groups"
        )
        if group_names:
            # A classifier's groups are the classes it outputs, so attribution may name its
            # target with them. A segmenter's are kinds of image: given as class names they
            # put the first kind's name under every attribution picture, the other kind's
            # images included. The probes and the embedding picture read `group_names`.
            key = "group_names" if task == "segmentation" else "class_names"
            made["extra"] = {key: list(group_names)}
    if corrupt is not None:
        made["corrupted_inputs"] = corrupt(picked)
        about["patching undoes"] = getattr(corrupt, "__name__", "corrupt") + " of the examples"
    if contrast is not None:
        if groups is None:
            raise ValueError("contrast names two groups, so it needs groups")
        sides = [inputs[groups == value][:16] for value in contrast]
        if any(len(side) == 0 for side in sides):
            raise ValueError(f"contrast {contrast!r}: a group with that value has no examples")
        made["positive_inputs"], made["negative_inputs"] = sides
        label = [group_names[v] if group_names else str(v) for v in contrast]
        about["steering direction"] = f"from {label[1]} towards {label[0]}"
    extra = {**made.pop("extra", {}), **(fields.pop("extra", None) or {})}
    about.update(fields.pop("about", None) or {})
    unknown = sorted(set(fields) - set(Context.__dataclass_fields__))
    if unknown:
        raise TypeError(f"not fields of an analysis Context: {', '.join(unknown)}")
    return Context(**{**made, **fields}, extra=extra, about=about)


def classification(
    request: Any,
    model: torch.nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    *,
    loss: Loss | None = None,
    class_names: Sequence[str] | None = None,
    **options: Any,
) -> Context:
    """A model that scores classes: `model(inputs)` is `(N, classes)`, `labels` are class indices.

    Attribution explains the score of each example's own class; an intervention is judged by
    that score too. Probes learn the classes from each layer. The loss is cross-entropy unless
    another is given.
    """
    return supervised(
        request,
        model,
        inputs,
        labels,
        loss=loss or torch.nn.functional.cross_entropy,
        task="classification",
        explains="the score of each example's own class",
        groups=options.pop("groups", labels),
        group_names=options.pop("group_names", class_names),
        example_targets=True,
        **options,
    )


def segmentation(
    request: Any,
    model: torch.nn.Module,
    images: torch.Tensor,
    masks: torch.Tensor,
    *,
    loss: Loss,
    from_logits: bool = True,
    **options: Any,
) -> Context:
    """A model that predicts a mask: `model(images)` is `(N, 1, H, W)`, logits by default.

    Attribution explains the mean foreground score of an image. An intervention is judged by
    Dice against the true mask, or mean foreground probability without targets.
    Give `metric` to judge by something else. Galleries show the predicted
    mask. `groups` (a kind for each image) gives the probes something to tell apart.
    """

    def probability(output: Any) -> torch.Tensor:
        values = output.float()
        return torch.sigmoid(values) if from_logits else values

    def dice(output: Any, batch: Any = None) -> torch.Tensor:
        values = probability(output).flatten(1)
        targets = batch[1] if isinstance(batch, (tuple, list)) and len(batch) >= 2 else None
        if targets is None:
            return values.mean(dim=1)
        # A thresholded mask has no gradient. An analysis that needs one (attribution
        # patching) gets the same formula on the probabilities: soft Dice.
        predicted = values if values.requires_grad else (values > 0.5).float()
        truth = (targets.to(values.device).float() > 0.5).float().flatten(1)
        intersection = (predicted * truth).sum(dim=1)
        denominator = predicted.sum(dim=1) + truth.sum(dim=1)
        return torch.where(
            denominator == 0,
            torch.ones_like(denominator),
            2.0 * intersection / denominator.clamp(min=1.0),
        )

    def render(values: torch.Tensor) -> torch.Tensor:
        # Galleries take N x H x W or N x H x W x 3: a mask from the output, or an input image.
        return probability(values).squeeze(1) if values.shape[1] == 1 else values.movedim(1, -1)

    options.setdefault("render", render)
    return supervised(
        request,
        model,
        images,
        masks,
        loss=loss,
        task="segmentation",
        forward=lambda x: model(x).flatten(1).mean(dim=1),
        explains="the mean foreground score of each image",
        metric=options.pop("metric", dice),
        judged_by=options.pop(
            "judged_by",
            "the Dice of each image's predicted mask against its true mask "
            "(higher is better; on probabilities where a gradient is needed); without "
            "targets, the share predicted as foreground (mean foreground probability)",
        ),
        **options,
    )


def regression(
    request: Any,
    model: torch.nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss: Loss | None = None,
    **options: Any,
) -> Context:
    """A model that predicts numbers: `model(inputs)` is `(N,)` or `(N, outputs)`.

    Attribution explains the prediction (the mean over the outputs when there are several),
    and an intervention is judged by the same number. The loss is the mean squared error
    unless another is given.
    """

    def prediction(output: Any) -> torch.Tensor:
        values = output.float()
        return values.flatten(1).mean(dim=1) if values.dim() > 1 else values

    return supervised(
        request,
        model,
        inputs,
        targets,
        loss=loss or torch.nn.functional.mse_loss,
        task="regression",
        forward=lambda x: prediction(model(x)),
        explains="each example's prediction",
        metric=options.pop("metric", prediction),
        judged_by=options.pop("judged_by", "each example's prediction"),
        **options,
    )
