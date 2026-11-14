"""DirectML backend, through the `torch-directml` package.

DirectML has no synchronise primitive and no memory API. Completion is forced
with a small device-to-host copy, and VRAM use has to come from the operating
system instead (see the telemetry probes).
"""

from __future__ import annotations

from typing import Any

from .base import Backend


class DirectMLBackend(Backend):
    name = "directml"
    has_sync = False

    def available(self) -> bool:
        try:
            import torch_directml

            return bool(torch_directml.is_available())
        except Exception:  # noqa: BLE001 - not installed, or a broken install
            return False

    def device(self, index: int = 0) -> Any:
        import torch_directml

        return torch_directml.device(index)

    def describe(self, device: Any) -> dict[str, Any]:
        import torch_directml

        try:
            # The adapter name comes back with a trailing NUL character.
            name = torch_directml.device_name(device.index or 0).replace("\x00", "").strip()
        except Exception:  # noqa: BLE001 - naming is best effort
            name = str(device)
        return {"device_name": name, "driver": None, "vram_total_mb": None}

    def synchronize(self, device: Any) -> None:
        import torch

        torch.empty(1, device=device).cpu()
