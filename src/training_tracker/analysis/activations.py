"""A history of activations: what a fixed batch of inputs does to chosen layers, epoch by epoch.

Analyses that follow hidden units through training (M-PHATE) need the state of the network at
many points in training. Keeping a checkpoint for each would fill a disk; what they read from a
checkpoint is only this, and it is small: 2 bytes for each sample and unit that is kept.

    recorder = ActivationRecorder(run, model, ["enc1", "enc2"], probe_inputs)
    for epoch in range(epochs):
        train_one_epoch()
        recorder.record(step)

With the Trainer, pass the recorder in `callbacks=` and it records at the end of every epoch.

The files are in the run directory under `artifacts/activations/`: one `step-NNNNNNNNN.pt` for
each call, holding a float16 tensor `(samples, units)` for each layer, and `index.jsonl`, which
gains one line for each call and is never rewritten. They are derived from the probe inputs, so
a bundle leaves them out unless checkpoints are included.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from .._util import durable_replace, now, private_mkdir, read_jsonl, safe_join, warn
from ..sdk.callbacks import Callback
from ..store.writer import JsonlWriter
from . import Sink, to_device
from .hooks import capture, preserved, resolve, unit_activations

__all__ = [
    "DIRECTORY",
    "ActivationRecorder",
    "comparable",
    "layer_activations",
    "read_history",
    "spread",
]

DIRECTORY = "artifacts/activations"
SCHEMA = 1


def spread(count: int, limit: int) -> list[int]:
    """`limit` indices spread evenly over `range(count)`, ends included; all of them if fewer."""
    if count <= limit:
        return list(range(count))
    if limit <= 1:
        return [0][:limit]
    return sorted({round(i * (count - 1) / (limit - 1)) for i in range(limit)})


def _checksum(tensor: torch.Tensor) -> str:
    """Tells one probe batch from another. Not a cryptographic hash: torch alone cannot make one."""
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    total = 0
    chunk = 1 << 20
    for start in range(0, len(raw), chunk):
        part = raw[start : start + chunk].to(torch.int64)
        weights = torch.arange(start, start + len(part), dtype=torch.int64) % 1_000_003 + 1
        total = (total + int((part * weights).sum())) % (1 << 61)
    return f"{tensor.dtype}:{'x'.join(str(n) for n in tensor.shape)}:{total:x}"


def read_history(run_dir: Path | str) -> tuple[Path, list[dict[str, Any]]]:
    """The directory and its records, oldest step first. A step recorded twice keeps the later.

    A record is left out when it is not of this schema or its file is not a plain name inside
    the directory: the run may have been imported from someone else's bundle.
    """
    directory = Path(run_dir) / DIRECTORY
    by_step: dict[int, dict[str, Any]] = {}
    for record in read_jsonl(directory / "index.jsonl"):
        if not isinstance(record, dict) or record.get("schema") != SCHEMA:
            continue
        step, name = record.get("step"), record.get("file")
        if type(step) is not int or step < 0 or not isinstance(name, str):
            continue
        path = safe_join(directory, name)
        if path is None or path.parent != directory or not path.is_file():
            continue
        by_step[step] = record
    return directory, [by_step[step] for step in sorted(by_step)]


def comparable(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The records that can be set beside the last: same probe, layers, widths and limit.

    A recorder refuses to add to a history made otherwise, but an index that was imported
    or put together by hand can hold both kinds, and their tensors do not stack.
    """
    # A record that does not say how it was made is like no other, itself included: two
    # with no probe named were not shown to have had the same one.
    records = [record for record in records if _described(record)]
    if not records:
        return []
    last = records[-1]
    keys = ("probe", "layers", "widths", "max_units")
    return [record for record in records if all(record.get(k) == last.get(k) for k in keys)]


def _described(record: dict[str, Any]) -> bool:
    probe, limit = record.get("probe"), record.get("max_units")
    return (
        isinstance(probe, str)
        and bool(probe)
        and isinstance(record.get("layers"), list)
        and bool(record["layers"])
        and isinstance(record.get("widths"), dict)
        and bool(record["widths"])
        and type(limit) is int
        and limit > 0
    )


def model_device(model: torch.nn.Module, otherwise: Any = None) -> Any:
    """Where a model's weights are, or its buffers where it has no weights."""
    for tensor in (*model.parameters(), *model.buffers()):
        return tensor.device
    return otherwise


def model_devices(model: torch.nn.Module) -> list[Any]:
    """Every device a model's weights and buffers are on, in the order first met."""
    found: list[Any] = []
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.device not in found:
            found.append(tensor.device)
    return found


@torch.no_grad()
def layer_activations(
    model: torch.nn.Module, layers: list[str], inputs: torch.Tensor
) -> dict[str, torch.Tensor]:
    """One float32 value on the CPU for each example and unit of each layer: `(N, units)`.

    A channel of a convolution or a position-wise unit of a token model counts as one unit, its
    value averaged over positions. The model runs in eval mode and is put back as it was.

    Each layer is reduced to its units as it is produced, so the layers' full outputs are
    not all held on the device until the pass ends. The examples still go through together:
    a layer that uses the statistics of its batch in eval mode would answer differently to
    a part of them.
    """
    # A model with no weights may still hold a buffer on a device.
    device = model_device(model, inputs.device)

    def units(tensor: torch.Tensor) -> torch.Tensor:
        return unit_activations(tensor.float())

    with preserved(model), capture(model, layers, to_cpu=True, reduce=units) as seen:
        model(to_device(inputs, device))
        missing = [name for name in layers if name not in seen]
        if missing:
            raise ValueError(f"these layers did not run in the forward pass: {missing}")
        return {name: seen[name] for name in layers}


class ActivationRecorder(Callback):
    """Saves the activations of one fixed batch of inputs each time `record` is called.

    `run` is a `Run` or a run directory. `inputs` is the probe batch: held-out examples, the
    same ones for the whole run, so draw them without shuffling or with a fixed seed. At most
    `max_samples` examples and `max_units` units of each layer are kept; a wider layer is
    thinned to units spread evenly over its width. With the defaults a record is at most 64 KB
    for each layer.

    A run that is resumed must be given the same probe batch, layers and limits: values for
    different inputs cannot be compared, so anything else is refused.
    """

    def __init__(
        self,
        run: Any,
        model: torch.nn.Module,
        layers: list[str],
        inputs: torch.Tensor,
        *,
        max_samples: int = 128,
        max_units: int = 256,
    ) -> None:
        if int(max_samples) < 2 or int(max_units) < 1:
            raise ValueError("max_samples must be at least 2 and max_units at least 1")
        if not layers or len(set(layers)) != len(layers):
            raise ValueError("layers must be a non-empty list of distinct layer names")
        if not isinstance(inputs, torch.Tensor) or inputs.dim() < 1 or len(inputs) < 2:
            raise ValueError("inputs must be a tensor holding at least two examples")
        for name in layers:
            resolve(model, name)  # a misspelt layer should stop the script before it trains
        self.run_dir = Path(getattr(run, "dir", run))
        # Given a directory and not a run that is training, the recorder writes as an
        # analysis does: only into the directory it began with, and with the store held.
        self._guard = Sink(run)
        self.model = model
        self.layers = list(layers)
        self.inputs = inputs[: int(max_samples)].detach().cpu().clone()
        self.max_units = int(max_units)
        self.probe = _checksum(self.inputs)
        self._sync_warned = False
        self._index = JsonlWriter(self.run_dir / DIRECTORY / "index.jsonl")
        _, earlier = read_history(self.run_dir)
        if earlier:
            self._same_as(earlier[-1])

    def _same_as(self, record: dict[str, Any], widths: dict[str, int] | None = None) -> None:
        mine = {"probe": self.probe, "layers": self.layers, "max_units": self.max_units}
        if widths is not None:
            mine["widths"] = widths
        changed = [key for key, value in mine.items() if record.get(key) != value]
        if changed:
            raise ValueError(
                f"this run already has activations recorded with another {' and '.join(changed)}. "
                "Activations of different inputs or units cannot be compared: give the recorder "
                "the same probe batch, layers and limits as before."
            )

    def record(self, step: int) -> Path:
        """Run the probe batch through the model and save what the layers produced."""
        step = int(step)
        if step < 0:
            raise ValueError("step must not be negative")
        values = layer_activations(self.model, self.layers, self.inputs)
        widths = {name: int(value.shape[1]) for name, value in values.items()}
        with self._guard.writing():
            return self._publish(step, values, widths)

    def _publish(self, step: int, values: dict[str, torch.Tensor], widths: dict[str, int]) -> Path:
        directory, earlier = read_history(self.run_dir)
        if earlier:
            self._same_as(earlier[-1], widths)
        stored = {}
        for name, value in values.items():
            kept = value[:, spread(widths[name], self.max_units)]
            # float16 holds about three digits and tops out at 65,504. The analyses compare a
            # unit with itself and its neighbours, so the digits are enough; the range is not
            # when an activation has blown up, and that must not be recorded as infinity.
            stored[name] = kept.clamp(-65000.0, 65000.0).nan_to_num(0.0).half()
        private_mkdir(directory)
        name = f"step-{step:09d}.pt"
        final = directory / name
        temporary = directory / f".{name}.{os.getpid()}.tmp"
        try:
            torch.save(stored, temporary)
            error = durable_replace(temporary, final)
            if error is not None and not self._sync_warned:
                self._sync_warned = True
                warn(f"artifact sync failed; may not survive a power cut: {error}")
        finally:
            temporary.unlink(missing_ok=True)
        self._index.write(
            {
                "schema": SCHEMA,
                "step": step,
                "t": now(),
                "file": name,
                "probe": self.probe,
                "samples": len(self.inputs),
                "layers": self.layers,
                "widths": widths,
                "max_units": self.max_units,
            }
        )
        return final

    def on_epoch_end(self, ctx: dict[str, Any]) -> None:
        self.record(ctx["step"])
