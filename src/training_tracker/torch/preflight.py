"""CPU arithmetic and small-batch measurements before allocating accelerator memory."""

from __future__ import annotations

import copy
import math
import os
import warnings
import weakref
from collections.abc import Mapping

import torch

from .._util import decode_number, read_json
from ..probes.preflight import scan_hardware

MB = 1024**2
CONTEXT_BYTES = 512 * MB
# Across 31 finished GPU trainings, host peaks were 1.0–3.2 GiB (median 2.1),
# independent of GPU use (3.2 GiB host beside 12.7 GiB on the card).
# The largest CPU check passes had the highest host peaks.
PROCESS_BYTES = 2 * 1024**3
# While the backward pass handles its largest tensor it holds that tensor's gradient on
# both sides of the operation, on top of everything autograd still retains.
WORKING_COPIES = 2
# The device footprint is larger than the allocator's peak: cached blocks, fragmentation
# and kernel workspaces. See docs/preflight.md for the runs this was compared with.
HIGH_FACTOR = 1.3
# A verdict of "fits" leaves this share of free memory for whatever else uses the card.
FITS_SHARE = 0.85


class PreflightError(RuntimeError):
    """A resource estimate exceeds the free capacity."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensors(item)


def _bytes(value, amp=False):
    return sum(
        t.numel() * (2 if amp and t.is_floating_point() else t.element_size())
        for t in _tensors(value)
    )


def _cut(value, count):
    if isinstance(value, torch.Tensor):
        # A copy: a slice would share the full batch's storage, and storage is what is counted.
        return value[:count].clone() if value.ndim else value
    if isinstance(value, Mapping):
        return {key: _cut(item, count) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_cut(item, count) for item in value)
    return value


def _count(batch):
    sizes = [t.shape[0] for t in _tensors(batch) if t.ndim]
    if not sizes or min(sizes) < 1 or len(set(sizes)) != 1:
        raise ValueError("batch tensors must have the same non-empty leading dimension")
    return sizes[0]


def scan_data(loader_or_dataset, batch):
    """Describe a sample without traversing the dataset."""
    count = _count(batch)
    dataset = getattr(loader_or_dataset, "dataset", loader_or_dataset)
    materialised = (
        isinstance(loader_or_dataset, (list, tuple))
        and bool(loader_or_dataset)
        and (isinstance(loader_or_dataset[0], (tuple, list, Mapping)))
    )

    def length(value):
        try:
            return len(value)
        except (TypeError, AttributeError):
            return None

    resident = getattr(dataset, "tensors", None)
    if isinstance(dataset, torch.Tensor):
        resident = dataset
    return {
        "examples": sum(_count(b) for b in loader_or_dataset) if materialised else length(dataset),
        "batches": length(loader_or_dataset)
        if materialised or hasattr(loader_or_dataset, "dataset")
        else None,
        "example": [{"shape": list(t.shape[1:]), "dtype": str(t.dtype)} for t in _tensors(batch)],
        "bytes_per_example": _bytes(batch) / count,
        "bytes_per_batch": _bytes(batch),
        "resident_bytes": _bytes(loader_or_dataset)
        if materialised
        else _bytes(resident)
        if resident is not None
        else None,
        "source": "sample tensor sizes; dataset/loader lengths; resident tensor storage only",
    }


def _verdict(low, high, free):
    status = (
        "unknown"
        if free is None
        else ("does not fit" if low > free else "tight" if high > FITS_SHARE * free else "fits")
    )
    return {
        "status": status,
        "needed_low_bytes": low,
        "needed_high_bytes": high,
        "free_bytes": free,
        "margin_bytes": None if free is None else free - high,
    }


CONFIDENCE = (
    "an estimate, compared with a handful of real runs (docs/preflight.md); not a guarantee"
)


def _storage(tensor):
    try:
        return tensor.untyped_storage()
    except (RuntimeError, NotImplementedError):
        # Sparse and other specialised tensors do not expose a dense storage.
        return None


def _measure(model, sample, loss_fn, forward):
    """One forward and backward pass on the CPU: what autograd keeps, and the largest tensor.

    Storage is counted, each one once, so a view, an in-place result and a block's output
    that is its last layer's output are not counted twice.
    """
    owned = {
        storage.data_ptr()
        for t in (*model.parameters(), *model.buffers())
        if (storage := _storage(t)) is not None
    }
    feed = {storage.data_ptr() for t in _tensors(sample) if (storage := _storage(t)) is not None}
    seen, retained = {}, {}
    alive = []  # keeps every storage in place, so an address cannot be reused within the pass

    def note(target, value):
        for tensor in _tensors(value):
            storage = _storage(tensor)
            if storage is None or not storage.nbytes() or storage.data_ptr() in owned:
                continue
            wide = tensor.is_floating_point() and tensor.element_size() > 2
            half = storage.nbytes() * 2 // tensor.element_size() if wide else storage.nbytes()
            target[storage.data_ptr()] = (storage.nbytes(), half)
            alive.append(tensor)

    def hook(module, args, output):
        note(seen, args)
        note(seen, output)

    handles = [module.register_forward_hook(hook) for module in model.modules()]
    try:
        model.zero_grad(set_to_none=True)
        if loss_fn is not None:
            loss = loss_fn(model, sample)
        else:
            output = (
                forward(sample)
                if forward
                else model(**sample)
                if isinstance(sample, Mapping)
                else model(*sample)
                if isinstance(sample, (tuple, list))
                else model(sample)
            )
            loss = (
                output.get("loss") if isinstance(output, Mapping) else getattr(output, "loss", None)
            )
            if not isinstance(loss, torch.Tensor) or not loss.requires_grad:
                loss = sum(t.float().sum() for t in _tensors(output) if t.requires_grad)
    finally:
        for handle in handles:
            handle.remove()
    if isinstance(loss, torch.Tensor) and loss.requires_grad:
        stack, visited = [loss.grad_fn], set()
        while stack:
            node = stack.pop()
            if node is None or node in visited:
                continue
            visited.add(node)
            names = [name for name in dir(node) if name.startswith("_saved_")]
            for name in names:
                try:
                    note(retained, getattr(node, name))
                except Exception:  # noqa: BLE001 - a node may refuse to show a saved value
                    continue
            # A Python autograd Function keeps its tensors here instead.
            note(retained, getattr(node, "saved_tensors", None))
            stack.extend(fn for fn, _ in getattr(node, "next_functions", ()))
        loss.backward()
    kept = {pointer: sizes for pointer, sizes in retained.items() if pointer not in feed}
    every = {**seen, **retained}
    return {
        "retained": sum(full for full, _ in kept.values()),
        "retained_amp": sum(half for _, half in kept.values()),
        "largest": max((full for full, _ in every.values()), default=0),
        "largest_amp": max((half for _, half in every.values()), default=0),
        "batch": _bytes(sample),
        "batch_amp": _bytes(sample, amp=True),
    }


@torch.no_grad()
def _measure_eval(model, sample, loss_fn, forward):
    """Measure live hooked tensor storage without retaining the tensors themselves."""
    excluded = {
        storage.data_ptr()
        for tensor in (*model.parameters(), *model.buffers(), *_tensors(sample))
        if (storage := _storage(tensor)) is not None
    }
    live = {}
    refs = {}
    current = [0, 0]
    peak = [0, 0]
    largest = [0, 0]

    def release(identity, pointer):
        refs.pop(identity, None)
        sizes, count = live[pointer]
        if count == 1:
            del live[pointer]
            for i in range(2):
                current[i] -= sizes[i]
        else:
            live[pointer] = sizes, count - 1

    def note(value):
        for tensor in _tensors(value):
            storage = _storage(tensor)
            if storage is None or not storage.nbytes() or storage.data_ptr() in excluded:
                continue
            identity, pointer = id(tensor), storage.data_ptr()
            if identity in refs:
                continue
            sizes = (
                storage.nbytes(),
                storage.nbytes() * 2 // tensor.element_size()
                if tensor.is_floating_point() and tensor.element_size() > 2
                else storage.nbytes(),
            )
            if pointer in live:
                previous, count = live[pointer]
                live[pointer] = previous, count + 1
            else:
                live[pointer] = sizes, 1
                for i in range(2):
                    current[i] += sizes[i]
                    largest[i] = max(largest[i], sizes[i])
            refs[identity] = weakref.ref(tensor, lambda ref, k=identity, p=pointer: release(k, p))
            # A view can outlive another observed view of its underlying tensor.
            if tensor._base is not None:
                note(tensor._base)

    def hook(module, args, kwargs, output):
        note(args)
        note(kwargs)
        note(output)
        for i in range(2):
            peak[i] = max(peak[i], current[i])

    handles = [m.register_forward_hook(hook, with_kwargs=True) for m in model.modules()]
    try:
        if loss_fn is not None:
            loss_fn(model, sample)
        elif forward is not None:
            forward(sample)
        elif isinstance(sample, Mapping):
            model(**sample)
        elif isinstance(sample, (tuple, list)):
            model(*sample)
        else:
            model(sample)
    finally:
        for handle in handles:
            handle.remove()
    return {
        "eval_live": peak[0],
        "eval_live_amp": peak[1],
        "eval_largest": largest[0],
        "eval_largest_amp": largest[1],
    }


@torch.enable_grad()
def estimate(
    model,
    batch,
    *,
    batch_size,
    eval_batch_size=None,
    optimizer="adamw",
    precision="fp32",
    loss_fn=None,
    forward=None,
    hardware=None,
    target="gpu",
):
    """Measure on the CPU what a training step keeps in memory, and extend it to a batch size.

    Callbacks follow the analysis convention: loss_fn(model, batch), forward(batch).
    The caller's model, gradients, buffers and CPU random state are restored.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if eval_batch_size is not None and (
        isinstance(eval_batch_size, bool)
        or not isinstance(eval_batch_size, int)
        or eval_batch_size < 1
    ):
        raise ValueError("eval_batch_size must be a positive integer")
    if target not in {"gpu", "cpu"}:
        raise ValueError("target must be gpu or cpu")
    if precision not in {"fp32", "amp"}:
        raise ValueError("precision must be fp32 or amp")
    if any(
        t.device.type != "cpu" for t in (*model.parameters(), *model.buffers(), *_tensors(batch))
    ):
        raise ValueError("preflight requires a CPU model and batch")
    count = _count(batch)
    weights = _bytes(list(model.parameters()) + list(model.buffers()))
    gradients = _bytes([p for p in model.parameters() if p.requires_grad])
    table = {"sgd": 0, "sgd_momentum": 1, "adam": 2, "adamw": 2, "rmsprop": 2}
    name = optimizer.lower() if isinstance(optimizer, str) else type(optimizer).__name__.lower()
    if name not in table and isinstance(optimizer, str):
        raise ValueError(f"unknown optimiser {name!r}")
    state = gradients * table.get(name, 0)
    source = f"{name} state-copy table, including lazy uninitialised state"
    if not isinstance(optimizer, str):
        state = 0
        for group in optimizer.param_groups:
            for param in group["params"]:
                layout = optimizer.state.get(param)
                if layout:
                    state += _bytes(layout)
                else:
                    if name not in table:
                        raise ValueError("uninitialised state for an unknown optimiser")
                    copies = table[name]
                    if name == "sgd":
                        copies = int(bool(group.get("momentum")))
                    if name in {"adam", "adamw"} and group.get("amsgrad"):
                        copies += 1
                    state += param.numel() * param.element_size() * copies
        source = "read optimiser tensor state; table for uninitialised parameters"
    hardware = dict(
        (scan_hardware(gpu=False) if target == "cpu" else scan_hardware())
        if hardware is None
        else hardware
    )
    for key in ("gpu_total_bytes", "gpu_used_bytes", "system_available_bytes", "disk_free_bytes"):
        value = hardware.get(key)
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"{key} must be finite and non-negative")
    original = copy.deepcopy(model.state_dict())
    modes = [(module, module.training) for module in model.modules()]
    grads = [(p, p.grad) for p in model.parameters()]
    rng = torch.get_rng_state()
    sizes = [1, 2] if count >= 2 else [1]
    if (
        any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
        and count >= 2
    ):
        sizes = [2, min(4, count)] if count > 2 else [2]
    amp = precision == "amp"
    passes = []
    try:
        model.train()
        for size in sizes:
            passes.append(_measure(model, _cut(batch, size), loss_fn, forward))
        if eval_batch_size is not None:
            model.load_state_dict(original)
            model.eval()
            for size, measured in zip(sizes, passes, strict=True):
                measured.update(_measure_eval(model, _cut(batch, size), loss_fn, forward))
    finally:
        model.load_state_dict(original)
        for module, mode in modes:
            module.training = mode
        for param, grad in grads:
            param.grad = grad
        torch.set_rng_state(rng)

    def line(key):
        """The fixed and per-example parts of one measured quantity."""
        values = [measured[key] for measured in passes]
        if len(sizes) == 1:
            return 0, values[0] / sizes[0]
        slope = (values[-1] - values[0]) / (sizes[-1] - sizes[0])
        return max(0, values[0] - slope * sizes[0]), max(0, slope)

    def account(suffix):
        retained_fixed, retained_each = line("retained" + suffix)
        largest_fixed, largest_each = line("largest" + suffix)
        _, batch_each = line("batch" + suffix)
        fixed = weights + gradients + state + retained_fixed + WORKING_COPIES * largest_fixed
        each = batch_each + retained_each + WORKING_COPIES * largest_each
        return {
            "fixed": fixed,
            "each": each,
            "retained": retained_fixed + retained_each * batch_size,
            "retained_each": retained_each,
            "retained_fixed": retained_fixed,
            "working": WORKING_COPIES * (largest_fixed + largest_each * batch_size),
            "batch": batch_each * batch_size,
        }

    def evaluation_account(suffix):
        live_fixed, live_each = line("eval_live" + suffix)
        working_fixed, working_each = line("eval_largest" + suffix)
        _, batch_each = line("batch" + suffix)
        return {
            "fixed": weights + state + live_fixed + working_fixed,
            "each": batch_each + live_each + working_each,
            "parts": {
                "weights": weights,
                "optimizer": state,
                "batch": batch_each * eval_batch_size,
                "activations_live": live_fixed + live_each * eval_batch_size,
                "forward_working": working_fixed + working_each * eval_batch_size,
                "gpu_context": CONTEXT_BYTES if target == "gpu" else 0,
            },
        }

    chosen = account("_amp" if amp else "")
    parts = {
        "weights": weights,
        "gradients": gradients,
        "optimizer": state,
        "batch": chosen["batch"],
        "activations_retained": chosen["retained"],
        "backward_working": chosen["working"],
        "gpu_context": CONTEXT_BYTES if target == "gpu" else 0,
    }
    checkpoint_bytes = _bytes(model.state_dict())
    context = parts["gpu_context"]
    allocator = sum(parts.values()) - context
    low = allocator + context
    high = math.ceil(allocator * HIGH_FACTOR) + context
    training = {"parts": parts, "allocator_bytes": allocator, "low_bytes": low, "high_bytes": high}
    evaluation = None
    deciding_phase = "training"
    if eval_batch_size is not None:
        evaluation = evaluation_account("_amp" if amp else "")
        evaluation["batch_size"] = eval_batch_size
        evaluation["sample_sizes"] = sizes
        evaluation["measured_live_bytes"] = [
            p["eval_live_amp" if amp else "eval_live"] for p in passes
        ]
        evaluation["allocator_bytes"] = sum(evaluation["parts"].values()) - context
        evaluation["low_bytes"] = evaluation["allocator_bytes"] + context
        evaluation["high_bytes"] = math.ceil(evaluation["allocator_bytes"] * HIGH_FACTOR) + context
        if evaluation["allocator_bytes"] > allocator:
            deciding_phase = "evaluation"
            allocator = evaluation["allocator_bytes"]
            low, high = evaluation["low_bytes"], evaluation["high_bytes"]
    total, used = hardware.get("gpu_total_bytes"), hardware.get("gpu_used_bytes")
    free = max(0, total - used) if total is not None and used is not None else None
    data = scan_data(None, batch)
    cpu_pass = gradients + max(
        measured["retained"] + WORKING_COPIES * measured["largest"] + measured["batch"]
        for measured in passes
    )
    system = (
        allocator
        if target == "cpu"
        else PROCESS_BYTES + weights + cpu_pass + 2 * _bytes(batch) / count * batch_size
    )
    resources = {
        "gpu": _verdict(low, high, free),
        "system": _verdict(
            system, math.ceil(system * HIGH_FACTOR), hardware.get("system_available_bytes")
        ),
        "disk": _verdict(
            checkpoint_bytes,
            math.ceil(checkpoint_bytes * HIGH_FACTOR),
            hardware.get("disk_free_bytes"),
        ),
    }

    if target == "cpu":
        resources["gpu"]["status"] = "not used"
        free = hardware.get("system_available_bytes")
    resource = resources["system" if target == "cpu" else "gpu"]

    def largest_fitting(numbers):
        """The largest batch whose high estimate gets the verdict "fits"."""
        if free is None or numbers["each"] <= 0:
            return None
        room = (math.floor(FITS_SHARE * free) - context) / HIGH_FACTOR - numbers["fixed"]
        return max(0, math.floor(room / numbers["each"]))

    largest = largest_fitting(chosen)
    largest_eval = largest_fitting(evaluation) if evaluation is not None else None
    suggestions = []
    if resource["status"] in {"does not fit", "tight"}:
        if deciding_phase == "evaluation":
            suggestions.append(
                "Evaluation decides the verdict. "
                + (
                    f"An evaluation batch size of {largest_eval} or less fits."
                    if largest_eval
                    else "No evaluation batch size fits within the budget."
                )
                + " Lowering the training batch alone cannot resolve this."
            )
        elif largest:
            suggestions.append(
                f"A batch size of {largest} or less gets the verdict fits in "
                + ("system memory." if target == "cpu" else "GPU memory.")
            )
            suggestions.append(
                "If your script can accumulate gradients: keep the effective batch size with "
                f"{math.ceil(batch_size / largest)} steps of {largest} before each update."
            )
        else:
            suggestions.append(
                "No batch size fits within the budget for "
                + ("system memory. " if target == "cpu" else "GPU memory. ")
                + "Use a smaller model, freeze layers or free more memory."
            )
        if target == "gpu" and not amp and hardware.get("amp_supported") is not False:
            half = account("_amp")
            if evaluation is not None:
                half_eval = evaluation_account("_amp")
                half = max(
                    (half, half_eval),
                    key=lambda n: (
                        n["fixed"] + n["each"] * (eval_batch_size if n is half_eval else batch_size)
                    ),
                )
            half_size = (
                eval_batch_size if evaluation is not None and half is half_eval else batch_size
            )
            half_high = (
                math.ceil((half["fixed"] + half["each"] * half_size) * HIGH_FACTOR) + CONTEXT_BYTES
            )
            prefix = "If your script and backend offer mixed precision: "
            suggestions.append(
                prefix
                + (
                    f"mixed precision would bring the high estimate to {_size(half_high)}, "
                    "which fits."
                    if half_high <= FITS_SHARE * free
                    else f"mixed precision alone is not enough (high estimate "
                    f"{_size(half_high)}); it allows a batch size of "
                    f"{largest_fitting(half) or 0}"
                    + (" for evaluation." if evaluation is not None and half is half_eval else ".")
                )
            )
    return {
        "training": training,
        "evaluation": evaluation,
        "deciding_phase": deciding_phase,
        "largest_eval_batch_size": largest_eval,
        "target": target,
        "batch_size": batch_size,
        "precision": precision,
        "optimizer": name,
        "parts": parts,
        "cpu_pass_bytes": cpu_pass,
        "sources": {
            "system": (
                "full training/evaluation allocator account plus resident data"
                if evaluation is not None
                else "full training allocator account plus resident data"
            )
            if target == "cpu"
            else "2 GiB process allowance + weights + measured largest CPU pass "
            "+ two batch copies + resident data",
            "weights": "parameter and buffer dtype arithmetic",
            "gradients": "trainable parameter dtype arithmetic",
            "optimizer": source,
            "batch": "sample tensor sizes, per example",
            "activations_retained": "tensors the autograd graph holds for the backward pass, "
            "each storage once, measured on the CPU at small batch sizes and extended",
            "backward_working": f"{WORKING_COPIES} copies of the largest tensor of the pass",
            "gpu_context": "not used for CPU training"
            if target == "cpu"
            else "512 MiB allowance; not measured",
        },
        "activations": {
            "bytes": chosen["retained"],
            "fixed_bytes": chosen["retained_fixed"],
            "bytes_per_example": chosen["retained_each"],
            "sample_sizes": sizes,
            "measured_bytes": [
                measured["retained_amp" if amp else "retained"] for measured in passes
            ],
            "largest_tensor_bytes": chosen["working"] / WORKING_COPIES,
            "working_copies": WORKING_COPIES,
            "source": "autograd saved tensors on the CPU, each storage once, extended in a "
            "straight line; floating tensors counted at 2 bytes for amp",
        },
        "bytes_per_example": chosen["each"],
        "fixed_bytes": chosen["fixed"],
        "allocator_bytes": allocator,
        "low_bytes": low,
        "high_bytes": high,
        "high_factor": HIGH_FACTOR,
        "fits_share": FITS_SHARE,
        "hardware": hardware,
        "data": data,
        "checkpoint_bytes": checkpoint_bytes,
        "checkpoint_source": "model tensor payload only; excludes serialisation and optimiser",
        "resources": resources,
        "largest_batch_size": largest,
        "suggestions": suggestions,
        "biggest_part": max(parts, key=parts.get),
        "confidence": CONFIDENCE,
        "uncertainty": [
            "Small CPU batches are extended in a straight line; shapes and control flow may "
            "change with the batch.",
            "Kernel workspaces, cached blocks and fragmentation are covered only by the "
            "high estimate's 30 percent.",
            "Data kept on the device is not in the account. "
            + (
                "Evaluation is not included without eval_batch_size."
                if evaluation is None
                else "Evaluation uses CPU hook observations; internal temporaries are unseen. "
                "It has not been compared with a real run yet."
            ),
            "The GPU context varies by backend; other programs and the display change free memory.",
            "Mixed precision counts floating activations at 2 bytes; operations that "
            "autocast leaves in full precision are undercounted.",
            "The system estimate excludes loader workers and caches; disk excludes "
            "logs and serialisation.",
        ],
    }


_NAMES = {
    "weights": "weights",
    "gradients": "gradients",
    "optimizer": "optimiser state",
    "batch": "the batch itself",
    "activations_retained": "activations kept for the backward pass",
    "backward_working": "working memory of the backward pass",
    "activations_live": "live evaluation activations",
    "forward_working": "forward working copy",
    "gpu_context": "GPU context (allowance, not measured)",
}
_RESOURCES = {"gpu": "GPU memory", "system": "System memory", "disk": "Disk"}


def _size(value):
    """Bytes as a short figure in binary units."""
    if value is None:
        return "unknown"
    for unit, scale in (("GiB", 1024**3), ("MiB", MB), ("KiB", 1024)):
        if value >= scale:
            return (
                f"{value / scale:.1f} {unit}"
                if value < 100 * scale
                else f"{value / scale:.0f} {unit}"
            )
    return f"{value / MB:.4f} MiB"


def format_report(report):
    """Say whether the training fits, where the memory goes, and what would fit."""
    lines = [
        f"Pre-flight: batch size {report['batch_size']}, {report['precision']}, "
        f"{report.get('optimizer', 'optimiser')}",
        "",
    ]
    precision_warning = (report.get("autocast") or {}).get("warning")
    cpu = report.get("target") == "cpu"
    for key, resource in report["resources"].items():
        if resource["status"] == "not used":
            lines.append("  GPU memory     not used (training on the CPU)")
            if precision_warning:
                lines.append("  Warning: " + precision_warning)
            continue
        lines.append(
            f"  {_RESOURCES.get(key, key):<14} {resource['status']:<13} needs "
            f"{_size(resource['needed_low_bytes'])} to {_size(resource['needed_high_bytes'])}, "
            f"{_size(resource['free_bytes'])} free"
        )
        if key == "gpu" and precision_warning:
            lines.append("  Warning: " + precision_warning)
    lines.append("  System account: " + report["sources"]["system"])
    if report.get("evaluation") is not None:
        lines.append(
            f"  Deciding phase: {report['deciding_phase']}; evaluation batch size "
            f"{report['evaluation']['batch_size']}"
        )
    parts = (
        report["evaluation"]["parts"]
        if report.get("deciding_phase") == "evaluation"
        else report["parts"]
    )
    total = sum(parts.values()) or 1
    lines += [
        "",
        f"Where the {report.get('deciding_phase', 'training')} memory goes (low estimate):"
        if cpu
        else "Where the GPU memory goes (low estimate):",
    ]
    each = report["activations"]["bytes_per_example"]
    for key, value in sorted(parts.items(), key=lambda item: -item[1]):
        if cpu and key == "gpu_context":
            continue
        note = (
            f"   grows with the batch: {_size(each)} an example"
            if (key == "activations_retained" and each)
            else ""
        )
        lines.append(
            f"  {_NAMES.get(key, key):<40} {_size(value):>10} {100 * value / total:>4.0f} %{note}"
        )
    gpu = report["resources"]["system" if cpu else "gpu"]
    biggest_key = max(parts, key=parts.get)
    biggest = _NAMES.get(biggest_key, biggest_key)
    if gpu["status"] == "does not fit":
        lines += [
            "",
            f"Why it does not fit: even the low estimate ({_size(gpu['needed_low_bytes'])}) is "
            f"more than the {_size(gpu['free_bytes'])} free in "
            + ("system memory. " if cpu else "GPU memory. ")
            + f"The biggest part is {biggest}.",
        ]
    elif gpu["status"] == "tight":
        lines += [
            "",
            f"Why it is tight: the low estimate fits, but the high one "
            f"({_size(gpu['needed_high_bytes'])}) is more than "
            f"{report.get('fits_share', FITS_SHARE):.0%} of the "
            f"{_size(gpu['free_bytes'])} free. It may run, and may fail part-way.",
        ]
    for name in ("system", "disk"):
        if report["resources"][name]["status"] == "does not fit":
            lines.append(
                f"{_RESOURCES[name]} does not fit: needs at least "
                f"{_size(report['resources'][name]['needed_low_bytes'])}, "
                f"{_size(report['resources'][name]['free_bytes'])} free."
            )
    if report["suggestions"]:
        lines += ["", "What would fit:"] + [f"  - {text}" for text in report["suggestions"]]
    sizes = report["activations"]["sample_sizes"]
    lines += [
        "",
        f"How sure: {report['confidence']}. Activations were measured on the CPU at batch "
        f"size{'s' if len(sizes) > 1 else ''} {' and '.join(str(n) for n in sizes)} and "
        "extended in a straight line"
        + (
            "."
            if len(sizes) > 1
            else "; with one size the fixed and per-example parts could not be separated."
        ),
        "Not in the account: " + " ".join(report["uncertainty"][1:3]),
    ]
    return "\n".join(lines)


def include_data(report, loader, batch, *, held=False):
    """Include the cheaply known resident dataset in the system account.

    `held` says the free-memory reading was taken in this process with the dataset already
    in it. That reading is already smaller by the dataset's size, so the dataset is not
    asked for a second time. A reading taken before the data was loaded (one supplied by
    the caller or the launcher) still has to make room for it.
    """
    data = scan_data(loader, batch)
    data["resident_in_account"] = not held
    report["data"] = data
    resource = report["resources"]["system"]
    counted = 0 if held else (data["resident_bytes"] or 0)
    if held and "sources" in report:
        report["sources"]["system"] = (
            report["sources"]["system"]
            .replace("plus resident data", "(resident data is already out of the free reading)")
            .replace("+ resident data", "(resident data is already out of the free reading)")
        )
    needed = resource["needed_low_bytes"] + counted
    report["resources"]["system"] = _verdict(
        needed, math.ceil(needed * HIGH_FACTOR), resource["free_bytes"]
    )
    if report.get("target") == "cpu":
        free, each = resource["free_bytes"], report["bytes_per_example"]
        resident = counted
        largest = (
            None
            if free is None or each <= 0
            else max(
                0,
                math.floor(
                    (math.floor(FITS_SHARE * free) / HIGH_FACTOR - report["fixed_bytes"] - resident)
                    / each
                ),
            )
        )
        report["largest_batch_size"] = largest
        evaluation = report.get("evaluation")
        if evaluation is not None:
            report["largest_eval_batch_size"] = (
                None
                if free is None or evaluation["each"] <= 0
                else max(
                    0,
                    math.floor(
                        (
                            math.floor(FITS_SHARE * free) / HIGH_FACTOR
                            - evaluation["fixed"]
                            - resident
                        )
                        / evaluation["each"]
                    ),
                )
            )
        report["suggestions"] = []
        if report["deciding_phase"] == "evaluation" and report["resources"]["system"]["status"] in {
            "does not fit",
            "tight",
        }:
            report["suggestions"].append(
                "Evaluation decides the verdict. "
                f"The largest evaluation batch that fits is {report['largest_eval_batch_size']}. "
                "Lowering the training batch alone cannot resolve this."
            )
        elif report["resources"]["system"]["status"] in {"does not fit", "tight"}:
            report["suggestions"].append(
                f"A batch size of {largest} or less gets the verdict fits in system memory."
                if largest
                else "No batch size fits in system memory with this resident dataset. "
                "Use a smaller model or keep less data in memory."
            )

    examples = data["examples"]
    largest = report["largest_batch_size"]
    if isinstance(examples, int) and examples > 0 and largest is not None and largest > examples:
        report["largest_batch_size"] = examples
        report["suggestions"] = [
            text
            for text in report["suggestions"]
            if not text.startswith(("A batch size of ", "If your script can accumulate gradients:"))
        ]
        report["suggestions"].insert(
            0,
            f"Any training batch size up to the data's size ({examples} examples) fits."
            if report.get("deciding_phase") == "evaluation"
            else f"Any batch size up to the data's size ({examples} examples) fits.",
        )
        if report["batch_size"] > examples and report.get("deciding_phase") != "evaluation":
            report["suggestions"].append(
                "If your script can accumulate gradients: keep the effective batch size with "
                f"{math.ceil(report['batch_size'] / examples)} steps of {examples} "
                "before each update."
            )


def include_checkpoints(report, policy):
    """Account for bounded retention and one temporary model checkpoint."""
    unbounded = policy.keep_last == 0 or policy.keep_every or policy.keep_improved
    copies = None if unbounded else policy.keep_last + bool(policy.best_metric) + 1
    report["checkpoint_retention"] = {
        "copies_including_temporary": copies,
        "bytes": None if copies is None else copies * report["checkpoint_bytes"],
    }
    if copies is not None:
        needed = copies * report["checkpoint_bytes"]
        report["resources"]["disk"] = _verdict(
            needed, math.ceil(needed * HIGH_FACTOR), report["hardware"].get("disk_free_bytes")
        )
    else:
        report["resources"]["disk"]["status"] = "unknown"
        report["uncertainty"].append(
            "Checkpoint retention is unbounded without a planned save count."
        )


def _half_precision(model) -> str | None:
    """The name of the half-precision type a model's weights are in, if any are."""
    for parameter in model.parameters():
        if parameter.dtype in (torch.float16, torch.bfloat16):
            return str(parameter.dtype).removeprefix("torch.")
    return None


def check(
    run,
    model,
    batch,
    *,
    batch_size,
    eval_batch_size=None,
    loader=None,
    target=None,
    autocast_dtype=None,
    **options,
):
    """Record and print an estimate, refusing an over-capacity account by default.

    autocast_dtype names the type used by torch.autocast; it does not change
    precision, so a script using autocast still passes precision="amp".
    """
    dtype = None
    if autocast_dtype is not None:
        if isinstance(autocast_dtype, str):
            dtype = {
                "bfloat16": "bfloat16",
                "bf16": "bfloat16",
                "float16": "float16",
                "fp16": "float16",
            }.get(autocast_dtype)
        elif autocast_dtype is torch.bfloat16:
            dtype = "bfloat16"
        elif autocast_dtype is torch.float16:
            dtype = "float16"
        if dtype is None:
            raise ValueError(
                'autocast_dtype must be torch.bfloat16, torch.float16, "bfloat16", '
                '"bf16", "float16" or "fp16"'
            )
    mode = os.environ.get("TT_PREFLIGHT", "error").lower()
    if mode == "off":
        return None
    half = _half_precision(model)
    if half:
        # The estimate comes from a forward and a backward pass on the CPU, where float16 and
        # bfloat16 arithmetic has no fast path. On a 1.5 billion parameter model loaded in
        # float16 it had not finished after ten minutes (a rented T4 machine, 2026-11-18).
        # Say so at once: a check that seems to hang is worse than no check.
        reason = (
            f"Pre-flight: not checked. The model's weights are {half}, and the check measures "
            "on the CPU, where half precision is too slow to finish. Run the check while the "
            "model is float32 (before converting it), or load it in float32 for the check."
        )
        print(reason)
        run.event("preflight_skipped", reason=reason, dtype=half)
        return None
    if target is None:
        target = "cpu" if getattr(run, "backend_name", None) == "cpu" else "gpu"
    report = estimate(
        model,
        batch,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        target=target,
        **options,
    )
    if loader is not None:
        # With no reading supplied, free memory was read just now, the loader's data in it.
        include_data(report, loader, batch, held=options.get("hardware") is None)
    include_checkpoints(report, run.checkpoints)
    if dtype is not None:
        descriptor = {}
        if getattr(run, "backend_name", None) is not None:
            paths = getattr(run, "paths", None)
            path = getattr(paths, "provenance_json", None)
            if path is not None:
                from ..store.compare import current_backend

                descriptor = current_backend(read_json(path, {}) or {})
        caps = descriptor.get("capabilities") or {}
        native = caps.get("bf16_native") if dtype == "bfloat16" else None
        probe_passed = caps.get("bf16" if dtype == "bfloat16" else "fp16")
        capability = descriptor.get("compute_capability")
        precision = {
            "autocast_dtype": dtype,
            "native": native,
            "probe_passed": probe_passed,
            "compute_capability": capability,
        }
        messages = []
        if dtype == "bfloat16" and native is False:
            detail = (
                f" (compute capability {capability}; native bfloat16 starts at 8.0)"
                if capability is not None
                else ""
            )
            messages.append(
                f"This card has no native bfloat16{detail}. PyTorch then emulates it, and "
                "the estimate does not count what that costs. On 2026-11-18 a Tesla T4 "
                "estimated at 6.3 to 8.0 GiB ran out of memory at 13.7 GiB in bfloat16; "
                "the same job used 6.5 GiB in float16. Use float16 with a gradient scaler "
                "on this card."
            )
        if dtype == "bfloat16" and probe_passed is False:
            messages.append(
                "bfloat16 did not compute correctly on this device when probed. "
                "Use float16 or full precision."
            )
        if messages:
            precision["warning"] = " ".join(messages)
        # A key of its own: `precision` has always been the string the estimate used.
        report["autocast"] = precision
    report["mode"] = mode
    run.event("preflight", report=report)
    text = format_report(report)
    print(text)
    if dtype is not None and report["autocast"].get("warning"):
        warnings.warn(report["autocast"]["warning"], RuntimeWarning, stacklevel=2)
    if any(r["status"] == "does not fit" for r in report["resources"].values()):
        if mode == "warn":
            warnings.warn(
                "The pre-flight check found that the run does not fit; the run continues because "
                "the environment variable TT_PREFLIGHT is set to warn "
                "(unset, the check stops the run).",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            refused = {
                key: value
                for key, value in report["resources"].items()
                if value["status"] == "does not fit"
            }
            run.event("preflight_refused", resources=refused, suggestions=report["suggestions"])
            target_resource = "system" if target == "cpu" else "gpu"
            evaluation_decides = report["deciding_phase"] == "evaluation"
            suggested_batch = (
                report["largest_eval_batch_size"]
                if evaluation_decides
                else report["largest_batch_size"]
            )
            suggestion = (
                f"Try {'evaluation ' if evaluation_decides else ''}batch {suggested_batch}. "
                if target_resource in refused and suggested_batch
                else "Free capacity or use a smaller model. "
            )
            needs = "; ".join(
                f"{_RESOURCES[key]} needs {_size(resource['needed_low_bytes'])}, "
                f"{_size(resource['free_bytes'])} free"
                for key, resource in refused.items()
            )
            message = (
                "Stopped before GPU transfer: "
                + needs
                + ". "
                + suggestion
                + "TT_PREFLIGHT=warn goes ahead anyway."
            )
            raise PreflightError(message, report)
    return report


def compare(run, report):
    """Record the measured torch peak beside the estimated GPU account."""
    from ..store.reader import RunReader

    run.flush()
    reader = RunReader(run.dir)
    records = [*reader.system(), *reader.scalars()]

    def peak(*keys):
        values = [decode_number(record.get("m", {}).get(key)) for record in records for key in keys]
        return max(
            (
                value * MB
                for value in values
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and value >= 0
            ),
            default=None,
        )

    measured = peak("gpu/torch_peak_mb")
    allocator = report["allocator_bytes"]
    result = {
        "estimated_allocator_bytes": allocator,
        "measured_peak_bytes": measured,
        "allocator_measured_to_estimated_ratio": measured / allocator
        if measured is not None and allocator
        else None,
        "source": "gpu/torch_peak_mb against allocator_bytes (both exclude context)",
    }
    for key in ("gpu/vram_used_mb", "proc/vram_mb"):
        measured_card = peak(key)
        if measured_card is not None:
            result["card"] = {
                "measured_peak_bytes": measured_card,
                "estimated_low_bytes": report["low_bytes"],
                "estimated_high_bytes": report["high_bytes"],
                "source": key,
            }
            break
    ratio = result["allocator_measured_to_estimated_ratio"]
    if ratio is not None and ratio > report.get("high_factor", HIGH_FACTOR):
        # The estimate is for batches the size of the sample. Three fine-tuning projects gave
        # the check their first two rows, trained on sequences of other lengths and measured
        # 1.4 to 5.2 times the estimate, each after a verdict of "fits" (rented T4, L4 and
        # A100 cards, 2026-11-18). A ratio in an event nobody reads did not tell them.
        caution = (
            "Look first at emulated bfloat16: its extra memory is outside the estimate. "
            if (report.get("autocast") or {}).get("warning")
            else ""
        )
        result["note"] = (
            f"Pre-flight comparison: training's peak GPU memory was {ratio:.1f} times the "
            f"estimate ({_size(measured)} measured by PyTorch, {_size(allocator)} estimated). "
            + caution
            + "The estimate is for batches like the sample it was given. If examples differ in "
            "size, as sequences of different lengths do, give the check a sample of the "
            "largest ones. For a small model the difference can also be library workspaces "
            "of a few hundred MiB, which the estimate does not count."
        )
        print(result["note"])
    run.event("preflight_comparison", **result)
    return result
