"""Apple Silicon compute through PyTorch MPS."""

from __future__ import annotations

import os
from typing import Any

from .base import Backend

_MB = 1024**2


class MpsBackend(Backend):
    name = "mps"
    has_sync = True

    def available(self) -> bool:
        try:
            import torch

            return bool(torch.backends.mps.is_built() and torch.backends.mps.is_available())
        except Exception:
            return False

    def device(self, index: int = 0) -> Any:
        import torch

        return torch.device("mps")

    def synchronize(self, device: Any) -> None:
        import torch

        torch.mps.synchronize()

    def autocast_device_type(self, device: Any) -> str:
        return "mps"

    def memory_stats(self, device: Any) -> dict[str, float] | None:
        import torch

        out = {}
        for function, key in (
            ("current_allocated_memory", "gpu/torch_allocated_mb"),
            ("driver_allocated_memory", "gpu/mps_driver_allocated_mb"),
        ):
            try:
                out[key] = getattr(torch.mps, function)() / _MB
            except Exception:
                pass
        return out or None

    def describe(self, device: Any) -> dict[str, Any]:
        from ..probes.hardware_darwin import darwin_info

        hardware = darwin_info()
        info = {
            "device_name": hardware.get("gpu", "Apple integrated GPU"),
            "driver": hardware.get("os_build"),
            "memory_shared": True,
        }
        if "PYTORCH_ENABLE_MPS_FALLBACK" in os.environ:
            info["mps_fallback_env"] = os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]
        try:
            import torch

            info["mps_recommended_max_memory_mb"] = torch.mps.recommended_max_memory() / _MB
        except Exception:
            pass
        return info
