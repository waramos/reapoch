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
                labels = list(hwmon.glob("temp*_label"))
                sensors = {
                    "edge": "gpu/temp_c",
                    "junction": "gpu/temp_hotspot_c",
                    "mem": "gpu/temp_mem_c",
                }
                for label in labels:
                    key = sensors.get(_read_text(label))
                    temp = _read_int(label.with_name(label.name.replace("_label", "_input")))
                    if key is not None and temp is not None and key not in out:
                        out[key] = temp / 1000.0
                # Older kernels write no labels, and a label set may name no edge sensor:
                # the first sensor is the card's temperature in both cases.
                if "gpu/temp_c" not in out:
                    temp = _read_int(hwmon / "temp1_input")
                    if temp is not None:
                        out["gpu/temp_c"] = temp / 1000.0
                fan = _read_int(hwmon / "fan1_input")
                if fan is not None and "gpu/fan_rpm" not in out:
                    out["gpu/fan_rpm"] = float(fan)
                power = _read_int(hwmon / "power1_average")
                if power is None:
                    power = _read_int(hwmon / "power1_input")
                if power is not None and "gpu/power_w" not in out:
                    out["gpu/power_w"] = power / 1_000_000.0
        except Exception:
            pass
        return out
