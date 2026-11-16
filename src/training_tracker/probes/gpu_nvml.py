"""NVIDIA telemetry via NVML on Windows and Linux, without a Python binding.

Select NVML index 0 by default. CUDA_VISIBLE_DEVICES selects its first UUID
(unique prefixes accepted), or its first ordinal when only one GPU exists or
CUDA_DEVICE_ORDER=PCI_BUS_ID. NVML order is not CUDA's FASTEST_FIRST order:
ambiguous numeric masks disable this probe instead of guessing. Empty/invalid
masks and MIG selectors also disable it. Only one physical GPU is sampled;
the environment belongs to the sampler, not necessarily the tracked process.
"""

from __future__ import annotations

import ctypes as C
import os
import sys
from typing import Any

from ._dll import system_dll
from .base import Probe

_MB = 1024**2
_NOT_AVAILABLE = 2**64 - 1


class _Memory(C.Structure):
    _fields_ = [("total", C.c_ulonglong), ("free", C.c_ulonglong), ("used", C.c_ulonglong)]


class _MemoryV2(C.Structure):
    # nvmlMemory_v2_t. Its `used` leaves out what the driver reserves, as
    # nvidia-smi does; v1 counts that as used (about 450 MB on an idle T4).
    _fields_ = [
        ("version", C.c_uint),
        ("total", C.c_ulonglong),
        ("reserved", C.c_ulonglong),
        ("free", C.c_ulonglong),
        ("used", C.c_ulonglong),
    ]


# NVML_STRUCT_VERSION(Memory, 2): the structure's size with the version in the top byte.
_MEMORY_V2 = C.sizeof(_MemoryV2) | (2 << 24)


class _Utilization(C.Structure):
    _fields_ = [("gpu", C.c_uint), ("memory", C.c_uint)]


class _Process(C.Structure):
    # nvmlProcessInfo_t for the v2/v3 functions; never pass to an unversioned API.
    _fields_ = [
        ("pid", C.c_uint),
        ("usedGpuMemory", C.c_ulonglong),
        ("gpuInstanceId", C.c_uint),
        ("computeInstanceId", C.c_uint),
    ]


class _Pci(C.Structure):
    _fields_ = [
        ("busIdLegacy", C.c_char * 16),
        ("domain", C.c_uint),
        ("bus", C.c_uint),
        ("device", C.c_uint),
        ("pciDeviceId", C.c_uint),
        ("pciSubSystemId", C.c_uint),
        ("busId", C.c_char * 32),
    ]


def _load_library():
    path = system_dll("nvml.dll") if sys.platform == "win32" else "libnvidia-ml.so.1"
    dll = C.CDLL(path)
    vp, uint = C.c_void_p, C.c_uint
    signatures = {
        "nvmlInit_v2": [],
        "nvmlShutdown": [],
        "nvmlDeviceGetCount_v2": [C.POINTER(uint)],
        "nvmlDeviceGetHandleByIndex_v2": [uint, C.POINTER(vp)],
        "nvmlDeviceGetUUID": [vp, C.c_char_p, uint],
        "nvmlDeviceGetPciInfo_v3": [vp, C.POINTER(_Pci)],
        "nvmlDeviceGetUtilizationRates": [vp, C.POINTER(_Utilization)],
        "nvmlDeviceGetMemoryInfo": [vp, C.POINTER(_Memory)],
        "nvmlDeviceGetMemoryInfo_v2": [vp, C.POINTER(_MemoryV2)],
        "nvmlDeviceGetName": [vp, C.c_char_p, uint],
        "nvmlDeviceGetTemperature": [vp, C.c_int, C.POINTER(uint)],
        "nvmlDeviceGetPowerUsage": [vp, C.POINTER(uint)],
        "nvmlDeviceGetFanSpeed": [vp, C.POINTER(uint)],
        "nvmlDeviceGetClockInfo": [vp, C.c_int, C.POINTER(uint)],
    }
    for kind in ("Compute", "Graphics"):
        for version in (2, 3):
            signatures[f"nvmlDeviceGet{kind}RunningProcesses_v{version}"] = [
                vp,
                C.POINTER(uint),
                C.POINTER(_Process),
            ]
    for name, args in signatures.items():
        function = getattr(dll, name, None)
        if function is not None:
            function.argtypes = args
            function.restype = C.c_int
    return dll


class NvmlGpuProbe(Probe):
    """Independent best-effort calls; unavailable probes never reload the library."""

    name = "gpu_nvml"

    def __init__(self, library=None) -> None:
        self._dll = None
        self._initialized = False
        self._device = C.c_void_p()
        self.device_index: int | None = None
        self.selection_rule: str | None = None
        if library is None and sys.platform != "win32" and not sys.platform.startswith("linux"):
            return
        try:
            self._dll = library if library is not None else _load_library()
            if self._call("nvmlInit_v2"):
                return
            self._initialized = True
            self._select_device()
        except Exception:
            pass
        if self.device_index is None:
            self.close()

    def _call(self, name, *args):
        try:
            return getattr(self._dll, name)(*args)
        except Exception:
            return -1

    def _handle(self, index):
        handle = C.c_void_p()
        if self._call("nvmlDeviceGetHandleByIndex_v2", index, C.byref(handle)):
            return None
        return handle

    def _select_device(self):
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is None:
            self.selection_rule = "nvml_index_zero"
            handle = self._handle(0)
            if handle:
                self.device_index, self._device = 0, handle
            return
        token = visible.split(",", 1)[0].strip()
        self.selection_rule = "cuda_mask_unsupported_or_empty"
        if (
            not token
            or token.startswith("MIG-")
            or not (token.isdecimal() or token.startswith("GPU-"))
        ):
            return
        count = C.c_uint()
        if self._call("nvmlDeviceGetCount_v2", C.byref(count)) or not 0 < count.value <= 256:
            return
        if token.isdecimal():
            ordinal = int(token)
            if ordinal >= count.value:
                return
            if count.value == 1:
                self.selection_rule = "cuda_single_device"
                handle = self._handle(0)
                if handle:
                    self.device_index, self._device = 0, handle
                return
            if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
                self.selection_rule = "cuda_numeric_order_ambiguous"
                return
        matches = []
        for index in range(count.value):
            handle = self._handle(index)
            if not handle:
                return
            if token.startswith("GPU-"):
                uuid = C.create_string_buffer(96)
                if self._call("nvmlDeviceGetUUID", handle, uuid, len(uuid)):
                    return
                if uuid.value.decode("ascii").startswith(token):
                    matches.append((index, handle))
            else:
                pci = _Pci()
                if self._call("nvmlDeviceGetPciInfo_v3", handle, C.byref(pci)):
                    return
                matches.append(((pci.domain, pci.bus, pci.device, bytes(pci.busId)), index, handle))
        if token.startswith("GPU-"):
            if len(matches) == 1:
                self.device_index, self._device = matches[0]
                self.selection_rule = "cuda_uuid"
        else:
            _, self.device_index, self._device = sorted(matches, key=lambda item: item[0])[ordinal]
            self.selection_rule = "cuda_pci_bus_order"

    def available(self) -> bool:
        return self._initialized and self.device_index is not None

    def _process_memory(self, pid):
        for kind in ("Compute", "Graphics"):
            for version in (3, 2):
                name = f"nvmlDeviceGet{kind}RunningProcesses_v{version}"
                if getattr(self._dll, name, None) is not None:
                    break
            else:
                continue
            count = C.c_uint()
            code = self._call(name, self._device, C.byref(count), None)
            if code not in (0, 7) or not 0 < count.value <= 4096:
                continue
            # One bounded fetch; a growing process list waits until the next tick.
            capacity = count.value
            processes = (_Process * capacity)()
            if self._call(name, self._device, C.byref(count), processes):
                continue
            for process in processes[: min(count.value, capacity)]:
                if process.pid == pid and process.usedGpuMemory != _NOT_AVAILABLE:
                    return process.usedGpuMemory / _MB
        return None

    def _memory(self) -> tuple[int, int] | None:
        """`(used, total)` in bytes, from the v2 call when the driver has it."""
        if getattr(self._dll, "nvmlDeviceGetMemoryInfo_v2", None) is not None:
            memory_v2 = _MemoryV2(version=_MEMORY_V2)
            if self._call("nvmlDeviceGetMemoryInfo_v2", self._device, C.byref(memory_v2)) == 0:
                return memory_v2.used, memory_v2.total
        memory = _Memory()
        if self._call("nvmlDeviceGetMemoryInfo", self._device, C.byref(memory)) == 0:
            return memory.used, memory.total
        return None

    def static_info(self) -> dict[str, Any]:
        """The selected card's name and total memory, for the hardware description."""
        info: dict[str, Any] = {}
        if not self.available():
            return info
        name = C.create_string_buffer(96)
        if self._call("nvmlDeviceGetName", self._device, name, len(name)) == 0 and name.value:
            info["name"] = name.value.decode("utf-8", "replace").strip()
        memory = self._memory()
        if memory is not None and memory[1] > 0:
            info["vram_total_mb"] = round(memory[1] / _MB, 1)
        return info

    def sample(self, pid: int | None = None) -> dict[str, float]:
        out: dict[str, float] = {}
        if not self.available():
            return out
        try:
            util = _Utilization()
            if self._call("nvmlDeviceGetUtilizationRates", self._device, C.byref(util)) == 0:
                out["gpu/util"] = float(util.gpu)
            memory = self._memory()
            if memory is not None:
                out["gpu/vram_used_mb"] = memory[0] / _MB
                out["gpu/vram_total_mb"] = memory[1] / _MB
            queries = [
                ("gpu/temp_c", "nvmlDeviceGetTemperature", (0,), 1),  # NVML_TEMPERATURE_GPU
                ("gpu/power_w", "nvmlDeviceGetPowerUsage", (), 1000),
                ("gpu/fan_pct", "nvmlDeviceGetFanSpeed", (), 1),
                ("gpu/clock_mhz", "nvmlDeviceGetClockInfo", (0,), 1),  # NVML_CLOCK_GRAPHICS
                ("gpu/mem_clock_mhz", "nvmlDeviceGetClockInfo", (2,), 1),  # NVML_CLOCK_MEM
            ]
            for key, name, args, divisor in queries:
                value = C.c_uint()
                if self._call(name, self._device, *args, C.byref(value)) == 0:
                    out[key] = value.value / divisor
            if pid is not None:
                memory_mb = self._process_memory(pid)
                if memory_mb is not None:
                    out["proc/vram_mb"] = memory_mb
        except Exception:
            pass
        return out

    def close(self) -> None:
        if self._initialized:
            self._call("nvmlShutdown")
        self._initialized = False
        self._device = C.c_void_p()
        self.device_index = None
        self._dll = None
