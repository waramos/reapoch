"""CUDA-reporting backends: NVIDIA CUDA and AMD ROCm.

PyTorch ROCm builds deliberately present themselves as CUDA:
`torch.cuda.is_available()` is True and the device is `"cuda"`. The two are
told apart by `torch.version.hip`, which is set only in ROCm builds. They
share everything except detection and description.
"""

from __future__ import annotations

from typing import Any

from .base import Backend

_MB = 1024**2


def _is_rocm_build() -> bool:
    import torch

    return bool(getattr(torch.version, "hip", None))


class CudaBackend(Backend):
    name = "cuda"
    has_sync = True

    def _matches_build(self) -> bool:
        return not _is_rocm_build()

    def available(self) -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available()) and self._matches_build()
        except Exception:  # noqa: BLE001 - a broken install is simply unavailable
            return False

    def device(self, index: int = 0) -> Any:
        import torch

        return torch.device("cuda", index)

    def describe(self, device: Any) -> dict[str, Any]:
        import torch

        index = device.index or 0
        info: dict[str, Any] = {"device_name": torch.cuda.get_device_name(index), "driver": None}
        try:
            total = torch.cuda.get_device_properties(index).total_memory
            info["vram_total_mb"] = round(total / _MB, 1)
        except Exception:  # noqa: BLE001
            info["vram_total_mb"] = None
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        return info

    def synchronize(self, device: Any) -> None:
        import torch

        torch.cuda.synchronize(device)

    def memory_stats(self, device: Any) -> dict[str, float] | None:
        import torch

        try:
            return {
                "gpu/torch_allocated_mb": torch.cuda.memory_allocated(device) / _MB,
                "gpu/torch_reserved_mb": torch.cuda.memory_reserved(device) / _MB,
                "gpu/torch_peak_mb": torch.cuda.max_memory_allocated(device) / _MB,
            }
        except Exception:  # noqa: BLE001
            return None

    def autocast_device_type(self, device: Any) -> str | None:
        return "cuda"


class RocmBackend(CudaBackend):
    """AMD ROCm. Covers nightly and official builds, on Windows and Linux."""

    name = "rocm"

    def _matches_build(self) -> bool:
        return _is_rocm_build()

    def describe(self, device: Any) -> dict[str, Any]:
        import torch

        info = super().describe(device)
        info.pop("cuda_version", None)
        info["hip_version"] = getattr(torch.version, "hip", None)
        return info
