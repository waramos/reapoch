"""CUDA-reporting backends: NVIDIA CUDA and AMD ROCm.

PyTorch ROCm builds deliberately present themselves as CUDA:
`torch.cuda.is_available()` is True and the device is `"cuda"`. The two are
told apart by `torch.version.hip`, which is set only in ROCm builds. They
share everything except detection and description.
"""

from __future__ import annotations

import os
from typing import Any

from .base import Backend

_MB = 1024**2


def _is_rocm_build() -> bool:
    import torch

    return bool(getattr(torch.version, "hip", None))


def rocm_arch_support(index: int = 0) -> dict[str, Any]:
    """The GPU's architecture and whether this torch build has code for it.

    Read-only: it queries the device's properties and the build's list of
    architectures, and never launches a kernel. A build without code for the
    card fails every operation with an invalid-image error, and an
    architecture override can hang the GPU, so this is known before anything
    runs. Empty when either value cannot be read.
    """
    import torch

    try:
        arch = str(torch.cuda.get_device_properties(index).gcnArchName).split(":", 1)[0]
        built = sorted({str(a).split(":", 1)[0] for a in torch.cuda.get_arch_list()})
    except Exception:  # noqa: BLE001 - older builds lack one or the other
        return {}
    if not arch or not built:
        return {}
    return {"gpu_arch": arch, "arch_in_build": arch in built, "build_archs": built}


def rocm_warnings(description: dict[str, Any]) -> list[tuple[str, str]]:
    """`(kind, message)` for each known hazard in a ROCm device description."""
    found = []
    arch = description.get("gpu_arch")
    if description.get("arch_in_build") is False:
        archs = ", ".join(description.get("build_archs") or [])
        found.append(
            (
                "backend_arch_unsupported",
                f"this torch build has no GPU code for {arch} (it has code for {archs}); "
                f"operations on the GPU will fail. Use a build that includes {arch}.",
            )
        )
    override = description.get("hsa_override")
    if override:
        found.append(
            (
                "hsa_override",
                f"HSA_OVERRIDE_GFX_VERSION={override} makes ROCm run code built for another GPU. "
                "On a card that code does not fit, the GPU can hang; if that GPU also drives "
                "the display, the desktop freezes.",
            )
        )
    return found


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

    def bfloat16_support(self, device: Any) -> tuple[bool | None, str | None]:
        """Read NVIDIA's compute capability without creating tensors or running kernels."""
        try:
            import torch

            if getattr(torch.version, "hip", None):
                return None, None
            major, minor = torch.cuda.get_device_capability(device.index or 0)
            return major >= 8, f"{major}.{minor}"
        except Exception:
            return None, None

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
        info.update(rocm_arch_support(device.index or 0))
        override = os.environ.get("HSA_OVERRIDE_GFX_VERSION")
        if override:
            info["hsa_override"] = override
        return info
