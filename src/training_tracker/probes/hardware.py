"""Static description of the machine. Best effort; never raises.

The Windows queries go through one PowerShell call, which takes a second or
two, so the result is cached under `$TT_HOME/cache` for a day.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .._util import atomic_write_json, now, read_json, sha256_text, windows_powershell
from ..paths import cache_dir
from .cpu import linux_limits

_CACHE_TTL_S = 24 * 3600

_POWERSHELL_QUERY = (
    "$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 "
    "Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed; "
    "$mem = Get-CimInstance Win32_PhysicalMemory; "
    "$os = Get-CimInstance Win32_OperatingSystem | Select-Object Caption,BuildNumber; "
    "[pscustomobject]@{ cpu = $cpu; "
    "ram_bytes = ($mem | Measure-Object -Property Capacity -Sum).Sum; "
    "ram_mts = ($mem | Select-Object -First 1 -ExpandProperty ConfiguredClockSpeed); "
    "os = $os } | ConvertTo-Json -Compress -Depth 4"
)


def _windows_info() -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        result = subprocess.run(
            # By its full path: asked for by name, Windows looks in the working directory
            # first, and that may be a project that arrived from elsewhere.
            [windows_powershell(), "-NoProfile", "-NonInteractive", "-Command", _POWERSHELL_QUERY],
            capture_output=True,
            text=True,
            timeout=30,
        )
        data = json.loads(result.stdout)
    except (subprocess.SubprocessError, OSError, ValueError):
        data = {}
    cpu = data.get("cpu") or {}
    if cpu.get("Name"):
        info["cpu"] = str(cpu["Name"]).strip()
        info["cpu_cores"] = cpu.get("NumberOfCores")
        info["cpu_threads"] = cpu.get("NumberOfLogicalProcessors")
        info["cpu_mhz"] = cpu.get("MaxClockSpeed")
    if data.get("ram_bytes"):
        info["ram_gb"] = round(int(data["ram_bytes"]) / 1024**3)
    if data.get("ram_mts"):
        info["ram_mts"] = int(data["ram_mts"])
    os_info = data.get("os") or {}
    if os_info.get("Caption"):
        info["os_name"] = str(os_info["Caption"]).strip()
        info["os_build"] = str(os_info.get("BuildNumber", ""))
    try:
        from .gpu_windows import gpu_static_info

        gpu = gpu_static_info()
    except Exception:  # noqa: BLE001
        gpu = {}
    if gpu.get("name"):
        info["gpu"] = gpu["name"]
        info["gpu_driver"] = gpu.get("driver")
        info["gpu_vram_mb"] = gpu.get("vram_total_mb")
    return info


def _read_first(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _pci_name(vendor: str, device: str, paths: tuple[Path, ...]) -> str:
    for path in paths:
        vendor_name = ""
        for line in _read_first(path).splitlines():
            if not line or line.startswith("#"):
                continue
            if not line.startswith("\t"):
                parts = line.split(None, 1)
                vendor_name = parts[1] if len(parts) == 2 and parts[0] == vendor else ""
            elif vendor_name and not line.startswith("\t\t"):
                parts = line.split(None, 1)
                if len(parts) == 2 and parts[0] == device:
                    return f"{vendor_name} {parts[1]}"
    return ""


def _nvidia_static_info() -> dict[str, Any]:
    """Name and total memory of the NVIDIA card NVML selects, or `{}`."""
    try:
        from .gpu_nvml import NvmlGpuProbe

        probe = NvmlGpuProbe()
    except Exception:  # noqa: BLE001 - no driver means no NVIDIA description
        return {}
    try:
        return probe.static_info()
    finally:
        probe.close()


def _linux_info(
    sys_root: Path = Path("/sys"),
    pci_paths: tuple[Path, ...] = (
        Path("/usr/share/hwdata/pci.ids"),
        Path("/usr/share/misc/pci.ids"),
    ),
    nvidia: Callable[[], dict[str, Any]] = _nvidia_static_info,
    proc_root: Path = Path("/proc"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> dict[str, Any]:
    info: dict[str, Any] = {}
    cpuinfo = _read_first(proc_root / "cpuinfo")
    for line in cpuinfo.splitlines():
        if line.startswith("model name"):
            info["cpu"] = line.split(":", 1)[1].strip()
            break
    info["cpu_threads"] = os.cpu_count()
    for line in _read_first(proc_root / "meminfo").splitlines():
        if line.startswith("MemTotal"):
            info["ram_gb"] = round(int(line.split()[1]) / 1024**2)
            break
    limits = linux_limits(proc_root, cgroup_root)
    if "cpu/usable_count" in limits:
        info["cpu_usable_threads"] = limits["cpu/usable_count"]
    drm = sys_root / "class/drm"
    best_total = -1
    nvidia_info: dict[str, Any] | None = None
    if drm.is_dir():
        for device in drm.glob("card*/device"):
            vendor = _read_first(device / "vendor")
            total = _read_first(device / "mem_info_vram_total")
            total_bytes = int(total) if total.isdigit() else 0
            named = ""
            # The NVIDIA driver publishes neither a VRAM size nor a product
            # name in sysfs; NVML has both.
            if vendor == "0x10de":
                nvidia_info = nvidia() if nvidia_info is None else nvidia_info
                named = nvidia_info.get("name", "")
                if not total_bytes and nvidia_info.get("vram_total_mb"):
                    total_bytes = int(nvidia_info["vram_total_mb"] * 1024**2)
            if total_bytes > best_total:
                best_total = total_bytes
                device_id = _read_first(device / "device")
                info["gpu_pci_id"] = f"{vendor}:{device_id}"
                info["gpu"] = (
                    named
                    or _read_first(device / "product_name")
                    or _pci_name(vendor.removeprefix("0x"), device_id.removeprefix("0x"), pci_paths)
                    or (f"Intel GPU ({info['gpu_pci_id']})" if vendor == "0x8086" else "")
                    or info["gpu_pci_id"]
                )
                # Unknown is not zero: a card that reports no size gets none.
                info["gpu_vram_mb"] = round(total_bytes / 1024**2, 1) if total_bytes else None
                module = (device / "driver").resolve().name if (device / "driver").exists() else ""
                release = platform.release()
                info["gpu_driver"] = (
                    _read_first(sys_root / "module" / module / "version")
                    or f"{module or 'unknown'} (kernel {release})"
                )
                # Older Linux records hashed the PCI ID and kernel release.
                info["gpu_driver_fingerprint"] = release
                version = _read_first(sys_root / "module/nvidia/version")
                if vendor == "0x10de" and version:
                    info["gpu_driver"] = version
                    info["gpu_driver_fingerprint"] = f"nvidia {version}"
    if "gpu" not in info:
        try:
            fallback = nvidia()
        except Exception:
            fallback = {}
        if fallback.get("name"):
            info["gpu"] = fallback["name"]
            if fallback.get("vram_total_mb") is not None:
                info["gpu_vram_mb"] = fallback["vram_total_mb"]
            version = _read_first(sys_root / "module/nvidia/version")
            info["gpu_driver"] = version or f"unknown (kernel {platform.release()})"
            info["gpu_driver_fingerprint"] = f"nvidia {version}" if version else platform.release()
    return info


def _collect() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "os_family": platform.system(),
        "machine": platform.machine(),
        "cpu": platform.processor(),
        "cpu_threads": os.cpu_count(),
    }
    try:
        if sys.platform == "win32":
            info.update(_windows_info())
        elif sys.platform == "darwin":
            from .hardware_darwin import darwin_info

            info.update(darwin_info())
        elif sys.platform.startswith("linux"):
            info.update(_linux_info())
    except Exception:  # noqa: BLE001 - description is best effort
        pass
    info["fingerprint"] = hardware_fingerprint(info)
    return info


def hardware_fingerprint(info: dict[str, Any]) -> str:
    """Short hash of GPU, driver and OS family: 'the same machine state'."""
    parts = [
        str(info.get("gpu_pci_id") or info.get("gpu") or ""),
        str(info.get("gpu_driver_fingerprint") or info.get("gpu_driver") or ""),
        str(info.get("os_family") or ""),
        str(info.get("cpu") or ""),
    ]
    return sha256_text("|".join(parts))[:12]


def system_info(refresh: bool = False) -> dict[str, Any]:
    """Hardware description, cached for a day."""
    path = cache_dir() / "hardware.json"
    if not refresh:
        cached = read_json(path)
        if cached and now() - cached.get("_cached_at", 0) < _CACHE_TTL_S:
            return {k: v for k, v in cached.items() if k != "_cached_at"}
    info = _collect()
    try:
        atomic_write_json(path, {**info, "_cached_at": now()})
    except OSError:
        pass
    return info
