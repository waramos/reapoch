"""PyTorch helpers: backend selection, capabilities, checkpoints.

Importing this module imports torch. The rest of `training_tracker` does not.

    from training_tracker.torch import select_device

    backend = select_device(run)
    model.to(backend.device)
"""

from __future__ import annotations

import os
import pickle
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

import torch

from .. import backends as _backends
from .. import settings
from .._util import warn
from ..backends import Backend, BackendUnavailable
from ..paths import load_machine_config
from ..probes.hardware import system_info
from ..sdk.run import active_run
from .capabilities import get_capabilities

__all__ = [
    "BackendInfo",
    "BackendUnavailable",
    "load_checkpoint",
    "save_checkpoint",
    "select_device",
]


@dataclass
class BackendInfo:
    """The backend a run is using. Recorded in `provenance.json`."""

    name: str
    device: Any
    device_name: str | None
    driver: str | None
    vram_total_mb: float | None
    framework: str
    requested: str
    selected_by: str
    fallback_from: str | None
    capabilities: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    _backend: Backend | None = field(default=None, repr=False)

    def synchronize(self) -> None:
        """Block until queued device work completes. Needed for honest timing."""
        self._backend.synchronize(self.device)

    def memory_stats(self) -> dict[str, float] | None:
        return self._backend.memory_stats(self.device)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "device": str(self.device),
            "device_name": self.device_name,
            "driver": self.driver,
            "vram_total_mb": self.vram_total_mb,
            "framework": self.framework,
            "requested": self.requested,
            "selected_by": self.selected_by,
            "fallback_from": self.fallback_from,
            "capabilities": self.capabilities,
            **self.details,
        }


_FALLBACK_OP = re.compile(r"operator '([^']+)'")
_fallback_seen: WeakKeyDictionary = WeakKeyDictionary()
_fallback_previous = warnings.showwarning


def _show_fallback_warning(message, category, filename, lineno, file=None, line=None):  # noqa: ANN001
    text = str(message)
    current = active_run()
    if current is not None and not current._finished:
        if "fall back to run on the CPU" in text or "fallback to CPU" in text:
            seen = _fallback_seen.setdefault(current, set())
            match = _FALLBACK_OP.search(text)
            op = match.group(1) if match else "unknown"
            if op not in seen:
                seen.add(op)
                current.event("op_cpu_fallback", op=op)
    _fallback_previous(message, category, filename, lineno, file, line)


def _watch_cpu_fallback(run: Any) -> None:
    """Watch warning text for reported fallbacks, once per operator per run.

    These are operators the framework announced as falling back to CPU, not
    evidence that no other fallbacks occurred. One process hook routes each
    warning to the active, unfinished run and still calls the prior handler.
    """
    global _fallback_previous
    _fallback_seen.setdefault(run, set())
    if warnings.showwarning is _show_fallback_warning:
        return
    _fallback_previous = warnings.showwarning
    warnings.showwarning = _show_fallback_warning


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def select_device(
    run: Any = None,
    backend: str | None = None,
    strict: bool | None = None,
    index: int = 0,
    probe: bool = True,
) -> BackendInfo:
    """Choose the compute backend, record it on the run, and return it.

    The request comes from, in order: the `backend` argument, the `TT_BACKEND`
    variable (set by `tt run --backend`), then `backend` in the run config.
    With no request, the machine's preference list is used, then the built-in
    order `rocm, cuda, directml, cpu`.

    If the requested backend is unavailable, another is used and the run
    records a `backend_fallback` event. With `strict` it raises instead.
    """
    config = getattr(run, "config", None) or {}
    requested = backend or os.environ.get("TT_BACKEND") or config.get("backend") or "auto"
    if strict is None:
        strict = settings.load().get("run.strict_device") or bool(
            config.get("strict_device", False)
        )
    preference = (load_machine_config().get("backends") or {}).get("preference")

    chosen, selected_by, fallback_from = _backends.resolve(requested, preference, strict)
    device = chosen.device(index)
    description = chosen.describe(device)

    # The OS knows the driver version and installed VRAM even when the
    # framework does not (DirectML reports neither).
    hardware = system_info()
    if chosen.name == "cpu":
        description["device_name"] = hardware.get("cpu") or description.get("device_name")
    else:
        description.setdefault("driver", None)
        if description.get("driver") is None:
            description["driver"] = hardware.get("gpu_driver")
        if description.get("vram_total_mb") is None:
            description["vram_total_mb"] = hardware.get("gpu_vram_mb")

    framework = f"torch {torch.__version__}"
    capabilities: dict[str, Any] = {}
    if probe:
        try:
            capabilities = get_capabilities(chosen, device, description, framework)
        except Exception as exc:  # noqa: BLE001 - probing must not stop a run
            warn(f"capability probe failed: {exc!r}")

    details = {
        k: v for k, v in description.items() if k not in ("device_name", "driver", "vram_total_mb")
    }
    info = BackendInfo(
        name=chosen.name,
        device=device,
        device_name=description.get("device_name"),
        driver=description.get("driver"),
        vram_total_mb=description.get("vram_total_mb"),
        framework=framework,
        requested=requested,
        selected_by=selected_by,
        fallback_from=fallback_from,
        capabilities=capabilities,
        details=details,
        _backend=chosen,
    )

    if fallback_from:
        warn(f"backend {fallback_from!r} is not available here; using {chosen.name!r} instead")
    if run is not None and hasattr(run, "register_backend"):
        memory = info.memory_stats if capabilities.get("memory_api", True) else None
        if memory is not None and info.memory_stats() is None:
            memory = None
        run.register_backend(info.to_dict(), sync=info.synchronize, memory_stats=memory)
        if chosen.name != "cpu":
            _watch_cpu_fallback(run)
        if fallback_from:
            run.event("backend_fallback", requested=fallback_from, used=chosen.name)
    return info


def _to_cpu(obj: Any) -> Any:
    """Recursively move tensors to the CPU so a checkpoint loads on any backend."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def save_checkpoint(
    run: Any,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    metrics: dict[str, float] | None = None,
    **extra: Any,
) -> Path:
    """Save model, optimiser and scheduler state through the run's checkpoint manager.

    `step` is the number of completed steps. Tensors are moved to the CPU first,
    so a checkpoint written under one backend resumes under another.

    Keep `extra` to tensors and plain Python values (numbers, strings, lists,
    dicts). `load_checkpoint` reads the file back without unpickling arbitrary
    objects, and refuses a file that holds anything else.
    """
    state: dict[str, Any] = {"step": int(step), "model": _to_cpu(model.state_dict())}
    if optimizer is not None:
        state["optimizer"] = _to_cpu(optimizer.state_dict())
    if scheduler is not None:
        state["scheduler"] = _to_cpu(scheduler.state_dict())
    state.update(_to_cpu(extra))
    return run.checkpoints.save(
        state, step=step, metrics=metrics, saver=lambda s, p: torch.save(s, p), suffix=".pt"
    )


def load_checkpoint(
    path: str | Path, map_location: Any = "cpu", weights_only: bool = True
) -> dict[str, Any]:
    """Load a checkpoint written by `save_checkpoint`.

    Such a checkpoint holds tensors and plain Python values only, so it loads
    with `weights_only=True`, which cannot run code. A file that needs more
    than that is refused with an error that says so.

    `weights_only=False` unpickles arbitrary objects, and unpickling can run
    any code the file's author chose. Pass it only for a file you created
    yourself, never for one that came from someone else or from `tt import`.
    """
    if not weights_only:
        return torch.load(path, map_location=map_location, weights_only=False)
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError as exc:
        name = Path(path).name if isinstance(path, (str, os.PathLike)) else "this file"
        raise pickle.UnpicklingError(
            f"{name} is not a weights-only checkpoint, so it was not loaded. "
            "Reading it needs load_checkpoint(path, weights_only=False), which unpickles "
            "arbitrary code: only do that for a file you created yourself."
        ) from exc
