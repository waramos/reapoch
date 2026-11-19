"""Backend registry and selection. See ARCHITECTURE.md §8.

Adding a backend is one module implementing `Backend` and one `register` call.
"""

from __future__ import annotations

from .base import Backend
from .cpu import CpuBackend
from .cuda import CudaBackend, RocmBackend
from .directml import DirectMLBackend
from .mps import MpsBackend
from .xpu import XpuBackend

__all__ = [
    "DEFAULT_ORDER",
    "Backend",
    "BackendUnavailable",
    "available_backends",
    "get",
    "register",
    "resolve",
]

_REGISTRY: dict[str, Backend] = {}

# Built-in preference when neither the run nor the machine config says otherwise.
# Prefer native XPU over the DirectML layer when both are present on Windows.
DEFAULT_ORDER = ["rocm", "cuda", "xpu", "directml", "mps", "cpu"]


class BackendUnavailable(RuntimeError):
    """Raised in strict mode when the requested backend cannot be used."""


def register(backend: Backend) -> None:
    if not backend.name:
        raise ValueError("a backend needs a name")
    _REGISTRY[backend.name] = backend


def get(name: str) -> Backend:
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY))
        available = ", ".join(available_backends()) or "none"
        raise KeyError(
            f"unknown backend {name!r} (known: {known}; available in this environment: {available})"
        ) from None


def names() -> list[str]:
    return list(_REGISTRY)


def available_backends() -> list[str]:
    """Names of backends usable in this environment, in default order."""
    ordered = DEFAULT_ORDER + [n for n in _REGISTRY if n not in DEFAULT_ORDER]
    return [n for n in ordered if n in _REGISTRY and _REGISTRY[n].available()]


def resolve(
    requested: str | None = None,
    preference: list[str] | None = None,
    strict: bool = False,
) -> tuple[Backend, str, str | None]:
    """Choose a backend.

    Order: an explicit request, then the machine's preference list, then the
    built-in default order. Returns `(backend, selected_by, fallback_from)`.
    `fallback_from` names the requested backend when it was unavailable and
    another was used instead; with `strict` that case raises.
    """
    if requested and requested != "auto":
        backend = get(requested)
        if backend.available():
            return backend, "explicit", None
        if strict:
            available = ", ".join(available_backends()) or "none"
            raise BackendUnavailable(
                f"backend {requested!r} was requested but is not available in this environment "
                f"(available: {available})"
            )
        fallback_from: str | None = requested
    else:
        fallback_from = None

    if preference:
        order, selected_by = list(preference), "machine_preference"
    else:
        order, selected_by = list(DEFAULT_ORDER), "default"
    # Unlisted backends and CPU stay reachable, so resolution always succeeds.
    order += [n for n in DEFAULT_ORDER if n not in order]
    for name in order:
        backend = _REGISTRY.get(name)
        if backend is not None and name != fallback_from and backend.available():
            return backend, ("fallback" if fallback_from else selected_by), fallback_from
    raise BackendUnavailable("no backend is available, not even cpu")


for _backend in (
    RocmBackend(),
    CudaBackend(),
    XpuBackend(),
    DirectMLBackend(),
    MpsBackend(),
    CpuBackend(),
):
    register(_backend)
