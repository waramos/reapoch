"""AMD GPU probe reading the `amdgpu` sysfs interface (Linux)."""

from __future__ import annotations

from pathlib import Path

from training_tracker.probes.base import Probe

_MB = 1024**2
_AMD_VENDOR = "0x1002"


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="ascii", errors="replace").strip()
    except Exception:
        return None


def _read_int(path: Path) -> int | None:
    text = _read_text(path)
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        return None


class LinuxAmdGpuProbe(Probe):
    """GPU utilisation, VRAM, temperature and power from amdgpu sysfs."""

    name = "gpu_linux_amd"

    def __init__(self, sysfs_root: str | Path = "/sys/class/drm") -> None:
        self._root = Path(sysfs_root)
        self._device: Path | None = None
        try:
            self._device = self._find_device()
        except Exception:
            self._device = None

    def _find_device(self) -> Path | None:
        best: Path | None = None
        best_mem = -1
        if not self._root.is_dir():
            return None
        for card in sorted(self._root.glob("card*")):
            dev = card / "device"
            if _read_text(dev / "vendor") != _AMD_VENDOR:
                continue
            mem = _read_int(dev / "mem_info_vram_total") or 0
            if mem > best_mem:
                best, best_mem = dev, mem
        return best

    def available(self) -> bool:
        try:
            return self._device is not None and self._device.is_dir()
        except Exception:
            return False

    def sample(self, pid: int | None = None) -> dict[str, float]:
        out: dict[str, float] = {}
        try:
            dev = self._device
            if dev is None:
                return out
            busy = _read_int(dev / "gpu_busy_percent")
            if busy is not None:
                out["gpu/util"] = float(max(0, min(100, busy)))
            used = _read_int(dev / "mem_info_vram_used")
            if used is not None:
                out["gpu/vram_used_mb"] = used / _MB
            total = _read_int(dev / "mem_info_vram_total")
            if total is not None:
                out["gpu/vram_total_mb"] = total / _MB
            for hwmon in sorted((dev / "hwmon").glob("hwmon*")):
                temp = _read_int(hwmon / "temp1_input")
                if temp is not None and "gpu/temp_c" not in out:
                    out["gpu/temp_c"] = temp / 1000.0
                power = _read_int(hwmon / "power1_average")
                if power is None:
                    power = _read_int(hwmon / "power1_input")
                if power is not None and "gpu/power_w" not in out:
                    out["gpu/power_w"] = power / 1_000_000.0
        except Exception:
            pass
        return out
