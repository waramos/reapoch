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
import threading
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
from ..backends.cuda import rocm_warnings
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

    def autocast_dtype(self) -> torch.dtype | None:
        """Choose a 16-bit type for a script that wants mixed precision on this card.

        Ask the run's backend which probed type to pass to torch.autocast.
        """
        if self.capabilities.get("bf16") and self.capabilities.get("bf16_native") is not False:
            return torch.bfloat16
        if self.capabilities.get("fp16"):
            return torch.float16
        return None

    def synchronize(self) -> bool:
        """Block until queued device work completes. Needed for honest timing.

        False when the backend says the wait failed: timings taken after it are not
        marked as synchronised.
        """
        self._backend.synchronize(self.device)
        return not getattr(self._backend, "_sync_failed", False)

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
# The operators already reported for each run that asked to be watched.
_fallback_seen: WeakKeyDictionary = WeakKeyDictionary()
# What `warnings.showwarning` was each time the hook was installed, oldest first.
_fallback_forward: list[Any] = []
_fallback_depth = threading.local()


def _show_fallback_warning(message, category, filename, lineno, file=None, line=None):  # noqa: ANN001
    depth = getattr(_fallback_depth, "value", 0)
    if depth == 0:
        text = str(message)
        current = active_run()
        seen = _fallback_seen.get(current) if current is not None else None
        if seen is not None and not current._finished:
            if (
                "fall back to run on the CPU" in text
                or "fallback to CPU" in text
                or "fallback from xpu to cpu" in text.lower()
            ):
                match = _FALLBACK_OP.search(text)
                op = match.group(1) if match else "unknown"
                if op not in seen:
                    seen.add(op)
                    current.event("op_cpu_fallback", op=op)
    # Normally this forwards to the handler found at the latest install. If
    # another library wrapped this hook and a later run then installed it
    # again, that handler leads back here: each time round, forward to the
    # handler found one install earlier, so the warning is shown exactly once.
    index = len(_fallback_forward) - 1 - depth
    if index < 0:
        return
    _fallback_depth.value = depth + 1
    try:
        _fallback_forward[index](message, category, filename, lineno, file, line)
    finally:
        _fallback_depth.value = depth


def _watch_cpu_fallback(run: Any) -> None:
    """Record the operators the framework reports as falling back to the CPU, once each.

    DirectML announces an unsupported operator through a Python warning and
    then quietly runs it on the CPU, which makes a "GPU" run partly a CPU run.
    This reads that warning text. It records what the framework announced: it
    is not proof that nothing else fell back.

    There is one hook per process however many runs ask to be watched. A
    warning is recorded on the run that is active when it is raised, never on
    a finished one, and whatever handled warnings before still handles them.
    """
    _fallback_seen.setdefault(run, set())
    if warnings.showwarning is _show_fallback_warning:
        return
    _fallback_forward.append(warnings.showwarning)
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
    order `rocm, cuda, xpu, directml, mps, cpu`.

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
        if chosen.name != "mps" and description.get("vram_total_mb") is None:
            description["vram_total_mb"] = hardware.get("gpu_vram_mb")

    framework = f"torch {torch.__version__}"
    capabilities: dict[str, Any] = {}
    if description.get("arch_in_build") is False:
        # Every kernel would fail with an invalid-image error, so the probe is
        # not started: its result is already known.
        reason = f"this torch build has no GPU code for {description.get('gpu_arch')}"
        capabilities = {
            **{name: False for name in ("fp32", "amp", "fp16", "bf16")},
            "errors": {"fp32": reason},
            "device_checked": None,
        }
    elif probe:
        try:
            capabilities = get_capabilities(chosen, device, description, framework)
        except Exception as exc:  # noqa: BLE001 - probing must not stop a run
            warn(f"capability probe failed: {exc!r}")

    # Declarations are cheap and must also reach runs with an older probe cache.
    try:
        native, compute_capability = chosen.bfloat16_support(device)
    except Exception:
        native, compute_capability = None, None
    capabilities = {**capabilities, "bf16_native": native}
    if compute_capability is not None:
        description["compute_capability"] = compute_capability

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
    hazards = rocm_warnings(description) if chosen.name == "rocm" else []
    for _, message in hazards:
        warn(message)
    if run is not None and hasattr(run, "register_backend"):
        register_backend(run, info)
        if chosen.name != "cpu":
            _watch_cpu_fallback(run)
        if fallback_from:
            run.event("backend_fallback", requested=fallback_from, used=chosen.name)
        for kind, message in hazards:
            run.event(kind, message=message)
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
    *,
    scaler: Any = None,
    capture_rng: bool = True,
    **extra: Any,
) -> Path:
    """Save model, optimiser and scheduler state through the run's checkpoint manager.

    `step` is the number of completed steps. Tensors are moved to the CPU first,
    so a checkpoint written under one backend resumes under another.
    Also captures an optional gradient scaler and global RNG state by default:
    Python, torch CPU, initialised CUDA/ROCm generators, XPU generators used by
    the model, available MPS, and NumPy's global generator only if NumPy is
    already imported. Independent generators, data-loader workers and sampler
    state are not captured.

    Keep `extra` to tensors and plain Python values (numbers, strings, lists,
    dicts). `load_checkpoint` reads the file back without unpickling arbitrary
    objects, and refuses a file that holds anything else.
    """
    state: dict[str, Any] = {"step": int(step), "model": _to_cpu(model.state_dict())}
    if optimizer is not None:
        state["optimizer"] = _to_cpu(optimizer.state_dict())
    if scheduler is not None:
        state["scheduler"] = _to_cpu(scheduler.state_dict())
    if scaler is not None:
        state["scaler"] = _to_cpu(scaler.state_dict())
    if capture_rng:
        import random
        import sys

        rng: dict[str, Any] = {"python": random.getstate(), "torch_cpu": torch.get_rng_state()}
        for name in ("cuda", "xpu", "mps"):
            # Reading XPU state initialises the device, even in an otherwise CPU run.
            if name == "xpu" and not any(
                tensor.device.type == "xpu" for tensor in (*model.parameters(), *model.buffers())
            ):
                continue
            backend = getattr(torch, name, None)
            try:
                if backend is None or not backend.is_available():
                    continue
                if name == "xpu":
                    rng[name] = [
                        _to_cpu(backend.get_rng_state(index))
                        for index in range(backend.device_count())
                    ]
                    continue
                if hasattr(backend, "is_initialized") and not backend.is_initialized():
                    continue
                if hasattr(backend, "get_rng_state_all"):
                    rng[name] = _to_cpu(backend.get_rng_state_all())
                elif hasattr(backend, "get_rng_state"):
                    rng[name] = _to_cpu(backend.get_rng_state())
            except Exception:
                warn(f"could not capture {name} random generator state")
        numpy = sys.modules.get("numpy")
        if numpy is not None:
            algorithm, keys, position, has_gauss, cached_gaussian = numpy.random.get_state()
            # Plain lists keep NumPy state compatible with weights-only loading.
            rng["numpy"] = (algorithm, keys.tolist(), position, has_gauss, cached_gaussian)
        state["rng_state"] = rng
    state.update(_to_cpu(extra))
    return run.checkpoints.save(
        state, step=step, metrics=metrics, saver=lambda s, p: torch.save(s, p), suffix=".pt"
    )


def load_checkpoint(
    path: str | Path,
    map_location: Any = "cpu",
    weights_only: bool = True,
    *,
    scaler: Any = None,
    restore_rng: bool = False,
) -> dict[str, Any]:
    """Load a checkpoint written by `save_checkpoint`.

    Such a checkpoint holds tensors and plain Python values only, so it loads
    with `weights_only=True`, which cannot run code. A file that needs more
    than that is refused with an error that says so.

    `weights_only=False` unpickles arbitrary objects, and unpickling can run
    any code the file's author chose. Pass it only for a file you created
    yourself, never for one that came from someone else or from `tt import`.

    Pass `scaler` to restore it and `restore_rng=True` to restore saved global
    generators; ordinary inspection leaves them alone. Missing keys in older
    checkpoints are ignored. Unavailable accelerator states are skipped with a
    warning, and NumPy state is restored only if NumPy is already imported.
    """
    try:
        state = torch.load(path, map_location=map_location, weights_only=weights_only)
    except pickle.UnpicklingError as exc:
        if not weights_only:
            raise
        name = Path(path).name if isinstance(path, (str, os.PathLike)) else "this file"
        raise pickle.UnpicklingError(
            f"{name} is not a weights-only checkpoint, so it was not loaded. "
            "Reading it needs load_checkpoint(path, weights_only=False), which unpickles "
            "arbitrary code: only do that for a file you created yourself."
        ) from exc
    if scaler is not None and state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    if restore_rng and state.get("rng_state"):
        import random
        import sys

        rng = state["rng_state"]
        if "python" in rng:
            random.setstate(rng["python"])
        if "torch_cpu" in rng:
            torch.set_rng_state(rng["torch_cpu"].cpu())
        for name in ("cuda", "xpu", "mps"):
            if name not in rng:
                continue
            backend = getattr(torch, name, None)
            try:
                if backend is None or not backend.is_available():
                    warn(f"could not restore {name} random generator state: backend unavailable")
                    continue
                if isinstance(rng[name], list):
                    count = backend.device_count()
                    for index, value in enumerate(rng[name][:count]):
                        backend.set_rng_state(value.cpu(), index)
                    if count != len(rng[name]):
                        warn(f"{name} device count changed; random generator restore is partial")
                else:
                    backend.set_rng_state(rng[name].cpu())
            except Exception:
                warn(f"could not restore {name} random generator state")
        numpy = sys.modules.get("numpy")
        if numpy is not None and "numpy" in rng:
            algorithm, keys, position, has_gauss, cached_gaussian = rng["numpy"]
            numpy.random.set_state(
                (algorithm, numpy.array(keys, dtype="uint32"), position, has_gauss, cached_gaussian)
            )
    return state


def register_backend(run: Any, info: BackendInfo) -> None:
    """Record `info` as the backend the run executes on, with its synchronise and memory calls."""
    memory = info.memory_stats if (info.capabilities or {}).get("memory_api", True) else None
    if memory is not None and info.memory_stats() is None:
        memory = None
    run.register_backend(info.to_dict(), sync=info.synchronize, memory_stats=memory)
