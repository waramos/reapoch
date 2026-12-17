"""Forward-hook helpers shared by the interpretability analyses.

Every analysis that reads or changes a layer's activations goes through these,
so hooks are always removed and a model is always left as it was found.

A layer's output has a **unit axis**: axis 1 for `(N, C, H, W)` outputs, where
a unit is a channel, and the last axis for `(N, D)` and `(N, T, D)` outputs,
where a unit is a hidden dimension.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import torch

__all__ = [
    "capture",
    "expand_units",
    "first_tensor",
    "intervene",
    "layer_name",
    "preserved",
    "replace_first_tensor",
    "resolve",
    "unit_activations",
    "unit_axis",
    "unit_count",
]

Layer = str | torch.nn.Module


def resolve(model: torch.nn.Module, layer: Layer) -> torch.nn.Module:
    """A submodule from its dotted name (as in `model.named_modules()`), or the module itself."""
    if isinstance(layer, torch.nn.Module):
        return layer
    layer = layer.partition(":")[0]
    modules = dict(model.named_modules())
    if layer not in modules:
        names = [name for name in modules if name][:10]
        raise KeyError(f"no layer named {layer!r}. Some available names: {', '.join(names)}")
    return modules[layer]


def layer_name(model: torch.nn.Module, layer: Layer) -> str:
    """The dotted name of a layer, for labelling results."""
    if isinstance(layer, str):
        return layer
    for name, module in model.named_modules():
        if module is layer:
            return name or type(layer).__name__
    return type(layer).__name__


def select_output(output: Any, layer: Layer) -> Any:
    """Read the requested entry, leaving unqualified outputs unchanged."""
    key = layer.partition(":")[2] if isinstance(layer, str) and ":" in layer else None
    if key is None:
        return output
    if not isinstance(output, Mapping):
        raise TypeError(
            f"layer {layer!r} needs a mapping output; available keys: none "
            f"(output is {type(output).__name__})"
        )
    if key not in output:
        raise KeyError(f"layer {layer!r} has no entry {key!r}; available keys: {list(output)}")
    return output[key]


def _replace_output(output: Any, layer: Layer, new: torch.Tensor) -> Any:
    if isinstance(layer, str) and ":" in layer:
        key = layer.partition(":")[2]
        return {**output, key: replace_first_tensor(output[key], new)}
    return replace_first_tensor(output, new)


def first_tensor(output: Any) -> torch.Tensor:
    """The tensor a module produced. Modules that return a tuple, list or dict give their first."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, dict):
        output = list(output.values())
    if isinstance(output, (list, tuple)):
        for value in output:
            if isinstance(value, torch.Tensor):
                return value
    raise TypeError(f"layer output of type {type(output).__name__} contains no tensor")


def replace_first_tensor(output: Any, new: torch.Tensor) -> Any:
    """`output` with its first tensor swapped for `new`, keeping the container type."""
    if isinstance(output, torch.Tensor):
        return new
    if isinstance(output, dict):
        replaced, done = {}, False
        for key, value in output.items():
            if not done and isinstance(value, torch.Tensor):
                replaced[key], done = new, True
            else:
                replaced[key] = value
        return replaced
    if isinstance(output, (list, tuple)):
        items, done = [], False
        for value in output:
            if not done and isinstance(value, torch.Tensor):
                items.append(new)
                done = True
            else:
                items.append(value)
        return type(output)(items) if not hasattr(output, "_fields") else type(output)(*items)
    raise TypeError(f"layer output of type {type(output).__name__} contains no tensor")


def unit_axis(tensor: torch.Tensor) -> int:
    """Which axis indexes units: 1 for `(N, C, H, W)`-like outputs, otherwise the last."""
    if tensor.dim() < 2:
        raise ValueError(f"a layer output needs a batch axis and a unit axis, got {tensor.dim()}-D")
    return 1 if tensor.dim() >= 4 else tensor.dim() - 1


def unit_count(tensor: torch.Tensor) -> int:
    return int(tensor.shape[unit_axis(tensor)])


def unit_activations(tensor: torch.Tensor, reduce: str = "mean") -> torch.Tensor:
    """One activation per example and unit: `(N, U)`.

    Spatial positions (for channel outputs) and sequence positions (for token
    outputs) are reduced with `mean` or `max`.
    """
    if reduce not in ("mean", "max"):
        raise ValueError("reduce must be 'mean' or 'max'")
    if tensor.dim() == 2:
        return tensor
    axis = unit_axis(tensor)
    moved = tensor.movedim(axis, 1).flatten(2)  # (N, U, positions)
    return moved.mean(dim=2) if reduce == "mean" else moved.amax(dim=2)


def expand_units(values: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Reshape per-unit values, `(U,)` or `(N, U)`, so they broadcast against a layer output."""
    axis = unit_axis(like)
    shape = [1] * like.dim()
    shape[axis] = like.shape[axis]
    if values.dim() == 2:
        shape[0] = values.shape[0]
    return values.reshape(shape).to(device=like.device, dtype=like.dtype)


@contextmanager
def capture(
    model: torch.nn.Module,
    layers: Iterable[Layer],
    detach: bool = True,
    to_cpu: bool = False,
    reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> Iterator[dict[str, torch.Tensor]]:
    """Record the output of each named layer during forward passes inside the block.

        with capture(model, ["encoder.2"]) as seen:
            model(x)
        activations = seen["encoder.2"]

    Each forward pass overwrites the previous record. With `detach=False` the
    tensors stay attached to the graph, so gradients with respect to them can
    be taken with `torch.autograd.grad`. Hooks are removed on exit.

    The record holds the layer's output as it left the layer. Many models
    change that tensor in place straight afterwards (`ReLU(inplace=True)`,
    `out += identity`), so a detached record is a copy, and with
    `detach=False` the rest of the model is handed a copy to work on, which
    leaves the recorded tensor untouched and still part of the graph.

    `reduce` (with `detach`) is applied to each output as it is produced, and only its
    result is kept: a caller that wants one value per unit does not hold every layer's
    full output on the device until the forward pass ends.
    """
    if reduce is not None and not detach:
        raise ValueError("reduce needs detach: a reduced record is not the layer's output")
    seen: dict[str, torch.Tensor] = {}
    handles = []
    try:
        for layer in layers:
            name = layer_name(model, layer)

            def hook(_module, _inputs, output, name=name):  # noqa: ANN001, ANN202
                tensor = first_tensor(select_output(output, name))
                if detach:
                    tensor = tensor.detach()
                    if reduce is not None:
                        tensor = reduce(tensor)
                    # `.detach()`, and `.to()` to where the tensor already is, share its
                    # storage. `copy=True` always makes a copy, and only one, from any device.
                    seen[name] = tensor.to("cpu" if to_cpu else tensor.device, copy=True)
                    return None
                seen[name] = tensor
                return _replace_output(output, name, tensor.clone())

            handles.append(resolve(model, layer).register_forward_hook(hook))
        yield seen
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def intervene(
    model: torch.nn.Module,
    edits: dict[Layer, Callable[[torch.Tensor], torch.Tensor]],
) -> Iterator[None]:
    """Replace layer outputs during forward passes inside the block.

    `edits` maps a layer to a function from its output tensor to the tensor to
    use instead. The function must return a new tensor rather than modify its
    argument in place. Hooks are removed on exit.
    """
    handles = []
    try:
        for layer, edit in edits.items():

            def hook(_module, _inputs, output, edit=edit, layer=layer):  # noqa: ANN001, ANN202
                return _replace_output(
                    output, layer, edit(first_tensor(select_output(output, layer)))
                )

            handles.append(resolve(model, layer).register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def preserved(model: torch.nn.Module, eval_mode: bool = True) -> Iterator[None]:
    """Run a block, then put the model back exactly as it was.

    Restores every submodule's train/eval flag and every parameter's
    `requires_grad` flag, and clears gradients on parameters that had none.
    Weights are not saved here; code that changes weights restores them itself.
    """
    modes = [(module, module.training) for module in model.modules()]
    flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    had_grad = {id(parameter) for parameter in model.parameters() if parameter.grad is not None}
    if eval_mode:
        model.eval()
    try:
        yield
    finally:
        for module, mode in modes:
            module.training = mode
        for parameter, flag in flags:
            parameter.requires_grad_(flag)
            if id(parameter) not in had_grad:
                parameter.grad = None


def _address(value: Any) -> int | None:
    """Where a tensor's memory starts, or None for anything without dense memory."""
    if not isinstance(value, torch.Tensor):
        return None  # a module's extra state can be any object
    try:
        return value.untyped_storage().data_ptr() or None
    except (RuntimeError, NotImplementedError):
        return None  # sparse and other specialised tensors expose no dense storage


def _unshared(model: torch.nn.Module, state: Any) -> Any:
    """`state`, with a copy of each tensor in it that shares memory with the model's own state.

    `model.state_dict()` hands out the model's live tensors, so a state taken that way changes
    as soon as other weights are written into the model.
    """
    if not isinstance(state, Mapping):
        return state  # load_state_dict says what is wrong with it
    own = {_address(value) for value in model.state_dict().values()} - {None}
    shared = [key for key, value in state.items() if _address(value) in own]
    if not shared:
        return state
    # A shallow copy keeps what load_state_dict reads besides the tensors (`_metadata`).
    state = copy.copy(state)
    for key in shared:
        state[key] = state[key].detach().clone()
    return state
