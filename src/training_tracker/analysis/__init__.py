"""Analysis of trained models: loss landscape, attribution, representations.

Everything here needs PyTorch and runs in a training environment. Results are
written into the run directory in the format described in
`training_tracker.store.analysis`, where the CLI and dashboard read them.

Use the functions directly from a script:

    from training_tracker.analysis import Sink
    from training_tracker.analysis.landscape import plane_2d

    sink = Sink(run, step=step, backend=backend.name)
    plane_2d(sink, model, loss_fn, loader, device=backend.device)

or after the fact with `tt analyze <run>`, which loads a checkpoint, calls the
`build` function of the project's `analysis_spec.py` and then the same functions
(see `runner.py`). `analysis.spec` has ready-made specs for common tasks.

Conventions shared by every analysis:

- `loss_fn(model, batch)` takes a batch that is already on the device and
  returns a scalar loss tensor (the mean over the batch).
- `loader` yields batches on the CPU, in the shape the training loop uses.
- Analyses never leave a model changed: weights, `requires_grad` flags and
  train/eval mode are restored before returning.
"""

from __future__ import annotations

import contextlib
import inspect
import os
import sys
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from ..store import analysis as _store
from ..store.trash import StoreBusy, run_store, store_lock

__all__ = [
    "Context",
    "RunMoved",
    "Sink",
    "Skip",
    "batch_size",
    "colormap",
    "normalize01",
    "require",
    "timer",
    "evaluate_loss",
    "overlay",
    "prepare_metric",
    "tensor_to_png",
    "to_device",
]

LossFn = Callable[[torch.nn.Module, Any], torch.Tensor]


def prepare_metric(metric: Callable) -> Callable:
    """Choose once whether a metric receives its output's batch."""
    if getattr(metric, "_analysis_metric", False):
        return metric
    try:
        parameters = list(inspect.signature(metric).parameters.values())
        takes_batch = (
            any(p.kind == p.VAR_POSITIONAL for p in parameters)
            or sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in parameters) >= 2
        )
    except (TypeError, ValueError):
        takes_batch = False

    def call(output: Any, batch: Any) -> torch.Tensor:
        return metric(output, batch) if takes_batch else metric(output)

    call._analysis_metric = True
    return call


def to_device(batch: Any, device: Any) -> Any:
    """Move every tensor in a batch (tensor, list, tuple or mapping) to `device`."""
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, Mapping):
        return {key: to_device(value, device) for key, value in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(to_device(value, device) for value in batch)
    return batch


def batch_size(batch: Any) -> int:
    """Number of examples in a batch, taken from its first tensor."""
    if isinstance(batch, torch.Tensor):
        return int(batch.shape[0]) if batch.dim() else 1
    if isinstance(batch, Mapping):
        batch = list(batch.values())
    if isinstance(batch, (list, tuple)):
        for value in batch:
            size = batch_size(value)
            if size:
                return size
    return 0


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    loss_fn: LossFn,
    loader: Iterable[Any],
    device: Any,
    max_batches: int | None = None,
) -> float:
    """Mean loss over a loader, weighted by batch size. Leaves the model's mode as it was."""
    # Per module, not just the top level: a model may keep some parts (a frozen
    # batch norm, say) in eval mode while the rest trains.
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    total, count = 0.0, 0
    try:
        for index, batch in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            batch = to_device(batch, device)
            size = batch_size(batch) or 1
            total += float(loss_fn(model, batch).item()) * size
            count += size
    finally:
        for module, mode in modes:
            module.training = mode
    return total / count if count else float("nan")


# --- images ----------------------------------------------------------------

# Anchor colours, low to high. Viridis is perceptually uniform and readable
# with colour-vision deficiency; the diverging map is for signed values.
_MAPS = {
    # Matplotlib's viridis and magma (van der Walt, Smith, Firing; CC0).
    "viridis": [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)],
    "magma": [(0, 0, 4), (81, 18, 124), (183, 55, 121), (252, 137, 97), (252, 253, 191)],
    # Match the dashboard's anchors for the other configurable sequential maps.
    "inferno": [
        (0, 0, 4),
        (50, 10, 94),
        (120, 28, 109),
        (187, 55, 84),
        (237, 105, 37),
        (249, 182, 65),
        (252, 255, 164),
    ],
    "plasma": [
        (13, 8, 135),
        (84, 2, 163),
        (139, 10, 165),
        (185, 50, 137),
        (219, 92, 104),
        (244, 136, 73),
        (240, 249, 33),
    ],
    "cividis": [
        (0, 32, 77),
        (28, 58, 110),
        (66, 78, 108),
        (104, 102, 112),
        (144, 130, 112),
        (189, 163, 92),
        (253, 234, 69),
    ],
    "greys": [
        (18, 20, 24),
        (64, 68, 74),
        (112, 116, 122),
        (160, 164, 170),
        (206, 210, 215),
        (245, 247, 250),
    ],
    # ColorBrewer RdBu, designed by Cynthia Brewer (colorbrewer2.org); see THIRD_PARTY_NOTICES.md.
    "diverging": [(33, 102, 172), (146, 197, 222), (247, 247, 247), (244, 165, 130), (178, 24, 43)],
}


def _resolve_colormap(name: str) -> tuple[str, str | None]:
    if isinstance(name, str) and name in _MAPS:
        return name, None
    note = f"Unknown colour map {name!r}; using viridis."
    warnings.warn(note, UserWarning, stacklevel=2)
    return "viridis", note


def colormap(values: torch.Tensor, name: str = "viridis") -> torch.Tensor:
    """Map a tensor of values in [0, 1] (H x W) to RGB floats in [0, 1] (H x W x 3)."""
    name, _ = _resolve_colormap(name)
    anchors = torch.tensor(_MAPS[name], dtype=torch.float32) / 255.0
    scaled = values.detach().float().cpu().clamp(0, 1) * (len(anchors) - 1)
    low = scaled.floor().long().clamp(max=len(anchors) - 2)
    weight = (scaled - low.float()).unsqueeze(-1)
    return anchors[low] * (1 - weight) + anchors[low + 1] * weight


def normalize01(values: torch.Tensor, signed: bool = False) -> torch.Tensor:
    """Scale to [0, 1]. With `signed`, zero maps to 0.5 and the largest magnitude to an end."""
    values = values.detach().float().cpu()
    values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    if signed:
        peak = values.abs().max().clamp(min=1e-12)
        return values / (2 * peak) + 0.5
    low, high = values.min(), values.max()
    return (values - low) / (high - low).clamp(min=1e-12)


def overlay(
    image: torch.Tensor, heat: torch.Tensor, alpha: float = 0.55, name: str = "viridis"
) -> torch.Tensor:
    """Blend a heat map (H x W in [0, 1]) over an image. Returns H x W x 3 in [0, 1].

    `image` is H x W, C x H x W or H x W x C with values in [0, 1]. It is shown
    in greyscale so the heat map's colour carries the attribution.
    """
    image = image.detach().float().cpu()
    if image.dim() == 3 and image.shape[0] in (1, 3) and image.shape[-1] not in (1, 3):
        image = image.permute(1, 2, 0)
    grey = image.mean(dim=-1) if image.dim() == 3 else image
    grey = normalize01(grey).unsqueeze(-1).expand(-1, -1, 3)
    return (1 - alpha) * grey + alpha * colormap(heat, name)


def tensor_to_png(image: torch.Tensor, scale: int = 1) -> bytes:
    """PNG bytes for H x W (grey) or H x W x 3 (RGB) values in [0, 1].

    `scale` enlarges small images by repeating pixels, which keeps them sharp.
    """
    image = image.detach().float().cpu().clamp(0, 1)
    if scale > 1:
        image = image.repeat_interleave(scale, dim=0).repeat_interleave(scale, dim=1)
    data = (image * 255).round().to(torch.uint8)
    height, width = data.shape[0], data.shape[1]
    return _store.encode_png(width, height, bytes(data.flatten().tolist()))


# --- recording -------------------------------------------------------------


class RunMoved(RuntimeError):
    """The run directory an analysis writes to is no longer the one it began with."""


# How long a write waits for a command that is moving runs before it gives up.
WRITE_WAIT_S = 60.0


def run_place(path: Path) -> tuple[Any, ...] | None:
    """What tells this directory from another at the same path, or None if it is gone.

    A filesystem that numbers nothing gives every directory the number 0. On Windows the
    time the directory was made stands in; elsewhere nothing does, and the result has one
    element: two directories at one path cannot then be told apart, which `docs/limits.md`
    says.
    """
    try:
        found = os.stat(path)
    except OSError:
        return None
    if found.st_ino:
        return (found.st_dev, found.st_ino)
    if sys.platform == "win32":
        return (found.st_dev, 0, found.st_ctime_ns)
    return (found.st_dev,)


def _store_identity(home: Path) -> str:
    """One name for a store however it is spelt, to hold its lock once and in one order.

    The directory's number where the filesystem gives one: on a volume that ignores
    case, two spellings of one store are still two strings.
    """
    try:
        found = os.stat(home)
    except OSError:
        found = None
    if found is not None and found.st_ino:
        return f"{found.st_dev}:{found.st_ino}"
    return os.path.normcase(os.path.realpath(home))


def _same_directory(one: Any, other: Any) -> bool:
    """Whether two paths are one directory. Never yes for two that merely cannot be told apart."""
    try:
        first, second = os.stat(one), os.stat(other)
    except OSError:
        first = second = None
    if first is not None and first.st_ino and second.st_ino:
        return (first.st_dev, first.st_ino) == (second.st_dev, second.st_ino)
    # A filesystem that numbers no directory gives every one the same nothing.
    return os.path.normcase(os.path.realpath(one)) == os.path.normcase(os.path.realpath(other))


class Sink:
    """Where analyses write their results: one run, at one training step.

    `target` is an active `Run`, or a run directory for analysis after the
    run has finished.
    """

    def __init__(
        self,
        target: Any,
        step: int | None = None,
        checkpoint: str | None = None,
        backend: str | None = None,
        about: dict[str, Any] | None = None,
        began_at: tuple[Any, ...] | None = None,
    ) -> None:
        self.run_dir = Path(getattr(target, "dir", target))
        # A run that is being trained is held by its process: no command moves it, and a
        # training script must not wait for, or fail on, a lock it has no need of. Asked
        # at each write: once the run has finished it is held no longer, and a sink kept
        # from before writes as one made for a directory does.
        self._run = target if hasattr(target, "dir") else None
        self.step = step
        self.checkpoint = checkpoint
        self.backend = backend
        # What the spec chose, in words (`Context.about`). Stored with every result's
        # settings, so a result says what it measured without the spec file to hand.
        self.about = about
        self.recorded: list[str] = []
        # An analysis takes minutes, and the run it reads is finished: nothing stops
        # `tt rm` or a forced import from moving it away meanwhile. The directory is
        # known by more than its path, so that a result is never written into a run
        # that has taken its place. `began_at` is what `run_place` gave before the
        # run's checkpoint was read; without it the sink's own beginning is used, and a
        # directory that is not there yet (a sink of one's own making) is not watched.
        self._began_at = began_at if began_at is not None else run_place(self.run_dir)

    def _training(self) -> bool:
        """Whether this process still holds the run: it trains it, or is closing it."""
        from ..sdk import run as sdk_run

        run = self._run
        if run is None:
            # A script may hand over `run.dir` and not the run, spelt in another way.
            active = sdk_run._active
            if active is not None and _same_directory(active.dir, self.run_dir):
                run = active
        if run is None or getattr(run, "_closed", None) is not False:
            return False
        # A process forked from the one that trains keeps a copy of the run that never
        # learns of its end: only the process that owns the run is exempt.
        owner = getattr(run, "_is_owner", None)
        return bool(owner()) if callable(owner) else False

    @contextlib.contextmanager
    def writing(self) -> Iterator[None]:
        """Hold the store's lock around a write into the run.

        Whatever moves a run holds that lock, so the directory checked here is the one
        written to. Raises `RunMoved` if it is not the one the analysis began with, and
        `StoreBusy` if the lock cannot be had: writing without it could cross a move.
        A run kept outside any store has no lock, and only the check; so has a run
        handed over as an active `Run`.
        """
        # By the path as given, as the commands that move runs find it, and by the real
        # one. Where a store's `runs` is a link into another store's, a command may move
        # the run through either, so both locks are held, always in the same order.
        homes: dict[str, Path] = {}
        if not self._training():
            for spelt in (self.run_dir, Path(os.path.realpath(self.run_dir))):
                home = run_store(spelt)
                if home is not None:
                    homes.setdefault(_store_identity(home), home)
        with contextlib.ExitStack() as held:
            for _, home in sorted(homes.items()):
                try:
                    held.enter_context(store_lock(home, WRITE_WAIT_S))
                except StoreBusy:
                    raise
                except OSError as exc:
                    # That the lock file cannot be opened now does not say that no command
                    # can move the run a moment later.
                    raise StoreBusy(
                        f"the store's lock cannot be taken ({exc}); nothing is written"
                    ) from None
            if self._began_at is not None and run_place(self.run_dir) != self._began_at:
                raise RunMoved(
                    f"run {self.run_dir.name} was removed or replaced while it was being "
                    "analysed; nothing more is written"
                )
            yield

    def record(
        self,
        kind: str,
        name: str,
        data: dict[str, Any],
        *,
        title: str | None = None,
        params: dict[str, Any] | None = None,
        images: dict[str, torch.Tensor | bytes] | None = None,
        seconds: float | None = None,
        image_scale: int = 1,
        backend: str | None = None,
    ) -> dict[str, Any]:
        """Store one result. Image tensors (H x W or H x W x 3 in [0, 1]) are encoded as PNG.

        `backend` names where this one result was computed, when that is not where the
        rest of the sink's results are.

        Returns the stored record; its `name` may carry a numeric suffix if
        the requested name was taken, and `images` lists the stored paths.
        """
        encoded = {
            key: value if isinstance(value, bytes) else tensor_to_png(value, image_scale)
            for key, value in (images or {}).items()
        }
        if self.about:
            params = {**(params or {}), "spec": dict(self.about)}
        with self.writing():
            record = _store.save_result(
                self.run_dir,
                kind,
                name,
                data,
                title=title,
                step=self.step,
                checkpoint=self.checkpoint,
                params=params,
                images=encoded,
                seconds=seconds,
                backend=backend or self.backend,
            )
        self.recorded.append(record["name"])
        return record

    def suffix(self) -> str:
        """`-step938` when the step is known, else empty. For building result names."""
        return f"-step{self.step}" if self.step is not None else ""


class Skip(Exception):  # noqa: N818 - not an error: the analysis does not apply
    """Raised by an analysis entry point when the context lacks what it needs."""


def require(ctx: Any, *fields: str) -> None:
    """Raise `Skip` naming the context fields that are missing."""
    missing = [name for name in fields if getattr(ctx, name, None) in (None, [], {})]
    if missing:
        raise Skip(f"needs {', '.join(missing)} in the analysis context")


class timer:  # noqa: N801 - used as a context manager, like a function
    """`with timer() as t: ...` then `t.seconds`."""

    def __enter__(self) -> timer:
        self._start = time.perf_counter()
        self.seconds = 0.0
        return self

    def __exit__(self, *exc: object) -> None:
        self.seconds = time.perf_counter() - self._start


@dataclass
class Context:
    """What `tt analyze` needs to know about a model. Built by the user's spec function.

    Only `model` and `device` are required. Each analysis uses the fields it
    needs and is skipped, with a message, when they are missing.
    """

    model: torch.nn.Module
    device: Any
    # Loss landscape and sharpness.
    loss_fn: LossFn | None = None
    loader: Iterable[Any] | None = None
    # Attribution: `forward(inputs)` returns scores (N x classes) or a scalar per example.
    forward: Callable[[torch.Tensor], torch.Tensor] | None = None
    inputs: torch.Tensor | None = None
    targets: torch.Tensor | None = None
    baseline: torch.Tensor | None = None
    # SHAP: a batch of typical inputs, shaped like `inputs`. The values explain how far an
    # input's score is from the mean score of these.
    background: torch.Tensor | None = None
    cam_layer: str | None = None  # name of a conv layer, for Grad-CAM
    # Token attribution (NLP).
    embedding_layer: str | None = None
    token_ids: torch.Tensor | None = None
    tokens: list[list[str]] | None = None
    # Representations: layer names to read, and optional labels for probes.
    layers: list[str] = field(default_factory=list)
    labelled_loader: Iterable[Any] | None = None  # yields (inputs, labels)
    encode: Callable[[torch.Tensor], torch.Tensor] | None = None  # inputs -> embedding
    # Generative models with a latent space.
    decode: Callable[[torch.Tensor], torch.Tensor] | None = None
    posterior: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None
    # Earlier checkpoints of the same run, oldest first, for trajectory plots.
    trajectory: list[tuple[int, dict[str, torch.Tensor]]] = field(default_factory=list)
    # Interventions on internal activations (units, patching, steering).
    # `metric(model_output[, batch])` judges an intervention: one value per example,
    # or a scalar. Without it, analyses fall back to
    # `forward` and `targets`, or to `loss_fn`.
    metric: Callable[..., torch.Tensor] | None = None
    # Activation patching: two batches of the same shape, where the model
    # behaves as wanted on the first and differently on the second.
    clean_inputs: torch.Tensor | None = None
    corrupted_inputs: torch.Tensor | None = None
    # What `loss_fn` needs beside the clean inputs when an intervention is judged by the
    # loss. Kept apart from `targets`, which attribution reads as the class to explain.
    intervention_targets: torch.Tensor | None = None
    # Steering: two batches that differ in one concept. The difference of their
    # mean activations is the direction that is added to a layer.
    positive_inputs: torch.Tensor | None = None
    negative_inputs: torch.Tensor | None = None
    # Turns a batch of model inputs or outputs into images, N x H x W or
    # N x H x W x 3 in [0, 1], for galleries. Not needed for image tensors.
    render: Callable[[torch.Tensor], torch.Tensor] | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    # What the spec chose, in words: which examples, what `metric` measures. `tt analyze`
    # stores it with each result. The factories in `analysis.spec` fill it in.
    about: dict[str, Any] = field(default_factory=dict)
    # What a pass over the data found, kept for the next analysis that asks for the same
    # pass. It holds while the model is unchanged, which every analysis leaves it.
    cache: dict[Any, Any] = field(default_factory=dict, repr=False, compare=False)
    call: Callable[[torch.nn.Module, Any], Any] | None = None


def call_model(model: torch.nn.Module, batch: Any, call: Callable | None = None) -> Any:
    """Call a model with the spec adapter, or with one positional input."""
    return model(batch) if call is None else call(model, batch)
