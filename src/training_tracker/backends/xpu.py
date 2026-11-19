"""Intel GPU compute through native PyTorch XPU, tested against fakes only."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any
from weakref import WeakSet

from .base import Backend

_MB = 1024**2


def _query(function: str, *args: Any) -> Any:
    """An unavailable or failing XPU query has no value."""
    try:
        import torch

        return getattr(torch.xpu, function)(*args)
    except Exception:
        return None


def _property(properties: Any, attribute: str) -> Any:
    """Read an attribute or mapping key from a device-properties object, or None."""
    if properties is None:
        return None
    try:
        return (
            properties.get(attribute)
            if isinstance(properties, Mapping)
            else getattr(properties, attribute, None)
        )
    except Exception:
        return None


def xpu_has_fp64(device: Any, details: Mapping[str, Any] | None = None) -> bool | None:
    """Whether an XPU device reports float64 support, or None when unknown."""
    if details is not None and details.get("has_fp64") is not None:
        return bool(details["has_fp64"])
    value = _property(_query("get_device_properties", device), "has_fp64")
    return None if value is None else bool(value)


class XpuBackend(Backend):
    name = "xpu"
    has_sync = True

    def __init__(self) -> None:
        self._sync_failed = False
        self._warned_runs: WeakSet[Any] = WeakSet()
        self._warned_global = False

    def available(self) -> bool:
        return bool(_query("is_available"))

    def device(self, index: int = 0) -> Any:
        import torch

        return torch.device("xpu", index)

    def _record_sync_failure(self, exc: BaseException) -> None:
        from .._util import warn
        from ..sdk.run import active_run

        detail = f"{type(exc).__name__}: {exc}"[:200]
        message = f"torch.xpu.synchronize failed; step timings may be unsynchronised ({detail})"
        current = active_run()
        if current is not None and not getattr(current, "_finished", False):
            try:
                if current in self._warned_runs:
                    return
                self._warned_runs.add(current)
            except TypeError:
                pass
            if hasattr(current, "event"):
                current.event("sync_failed", backend=self.name, message=detail)
            if hasattr(current, "_warn_once"):
                current._warn_once("xpu_sync_failed", message)
            else:
                warn(message)
            return
        if not self._warned_global:
            self._warned_global = True
            warn(message)

    def synchronize(self, device: Any) -> None:
        """Block until queued device work completes; record once if synchronise fails."""
        try:
            import torch

            torch.xpu.synchronize(device)
            self._sync_failed = False
        except Exception as exc:  # noqa: BLE001
            self._sync_failed = True
            self._record_sync_failure(exc)

    def autocast_device_type(self, device: Any) -> str:
        return "xpu"

    def memory_stats(self, device: Any) -> dict[str, float] | None:
        out = {}
        for function, key in (
            ("memory_allocated", "gpu/torch_allocated_mb"),
            ("max_memory_allocated", "gpu/torch_peak_mb"),
            ("memory_reserved", "gpu/torch_reserved_mb"),
        ):
            value = _query(function, device)
            if value is not None:
                try:
                    out[key] = value / _MB
                except (TypeError, ValueError):
                    pass
        try:
            free, total = _query("mem_get_info", device)
            total_mb = total / _MB
            used_mb = max(0.0, (total - free) / _MB)
            out.update({"gpu/vram_used_mb": used_mb, "gpu/vram_total_mb": total_mb})
        except (TypeError, ValueError):
            pass
        return out or None

    def describe(self, device: Any) -> dict[str, Any]:
        info = {}
        name = _query("get_device_name", device)
        if name is not None:
            info["device_name"] = name
        properties = _query("get_device_properties", device)
        for attribute, key in (
            ("driver_version", "driver"),
            ("total_memory", "vram_total_mb"),
            ("has_fp64", "has_fp64"),
            ("has_fp16", "has_fp16"),
        ):
            try:
                value = _property(properties, attribute)
                if value is None:
                    continue
                if attribute == "driver_version" and (
                    not value or (isinstance(value, str) and not value.strip())
                ):
                    continue
                if attribute == "total_memory" and value <= 0:
                    continue
                info[key] = value / _MB if attribute == "total_memory" else value
            except Exception:
                pass
        for variable, key in (
            ("PYTORCH_ENABLE_XPU_FALLBACK", "xpu_fallback_env"),
            ("PYTORCH_DEBUG_XPU_FALLBACK", "xpu_debug_fallback_env"),
        ):
            if variable in os.environ:
                info[key] = os.environ[variable]
        return info
