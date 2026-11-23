"""Standard-library capacity readings for CPU pre-flight checks."""

import json
import math
import shutil
import sys
from pathlib import Path

from ..paths import tt_home

MB = 1024**2
HARDWARE_ENV = "TT_PREFLIGHT_HARDWARE"


def scan_hardware(*, gpu=True):
    """Read system probes and free store space without selecting a torch device."""
    from . import default_probes, sample_once

    if gpu:
        probes = default_probes()
    else:
        if sys.platform == "darwin":
            from .darwin import DarwinProbe

            probes = [DarwinProbe()]
        else:
            from .cpu import CpuProbe

            probes = [CpuProbe()]
    try:
        values = sample_once(probes)
    finally:
        for probe in probes:
            probe.close()
    result = {"source": "system probes and shutil.disk_usage", "amp_supported": None}
    for name, key in (
        ("gpu_total_bytes", "gpu/vram_total_mb"),
        ("gpu_used_bytes", "gpu/vram_used_mb"),
    ):
        result[name] = values[key] * MB if key in values else None
    total, used = values.get("ram/total_mb"), values.get("ram/used_mb")
    available = (total - used) * MB if total is not None and used is not None else None
    if "ram/limit_mb" in values and "ram/cgroup_used_mb" in values:
        limited = (values["ram/limit_mb"] - values["ram/cgroup_used_mb"]) * MB
        available = min(available, limited) if available is not None else limited
    result["system_available_bytes"] = max(0, available) if available is not None else None
    path = Path(tt_home())
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        result["disk_free_bytes"] = shutil.disk_usage(path).free
    except OSError:
        result["disk_free_bytes"] = None
    return result


def read_hardware(value):
    """Accept only a complete, finite capacity reading from the launcher."""
    try:
        result = json.loads(value)
        if not isinstance(result, dict):
            return None
        for key in (
            "gpu_total_bytes",
            "gpu_used_bytes",
            "system_available_bytes",
            "disk_free_bytes",
        ):
            number = result[key]
            if number is not None and (
                isinstance(number, bool)
                or not isinstance(number, (int, float))
                or not math.isfinite(number)
                or number < 0
            ):
                return None
        if result.get("amp_supported") is not None and not isinstance(
            result["amp_supported"], bool
        ):
            return None
        if not isinstance(result.get("source"), str):
            return None
        return result
    except (TypeError, ValueError, KeyError, OverflowError):
        return None
