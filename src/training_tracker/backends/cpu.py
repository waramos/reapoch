"""CPU backend: always available, and the reference for numerical checks."""

from __future__ import annotations

import platform
from typing import Any

from .base import Backend


class CpuBackend(Backend):
    name = "cpu"
    has_sync = True  # CPU work is synchronous; there is nothing to wait for

    def available(self) -> bool:
        return True

    def device(self, index: int = 0) -> Any:
        import torch

        return torch.device("cpu")

    def describe(self, device: Any) -> dict[str, Any]:
        import torch

        return {
            "device_name": platform.processor() or "CPU",
            "driver": None,
            "vram_total_mb": None,
            "threads": torch.get_num_threads(),
        }

    def autocast_device_type(self, device: Any) -> str | None:
        return "cpu"
