"""The telemetry probe interface. See ARCHITECTURE.md §9.

A probe reads a few system measurements. Probes must be cheap (well under
50 ms per sample), must never raise from `available()` or `sample()`, and must
use only the standard library plus operating-system facilities.

Metric keys are shared across platforms so the dashboard needs no
platform-specific code:

    cpu/util            system CPU utilisation, percent, since the previous sample
    ram/used_mb         system memory in use
    ram/total_mb        system memory installed
    ram/limit_mb        memory limit of the cgroup the process is in (Linux, only if limited)
    ram/cgroup_used_mb  memory that cgroup is using (Linux, only if limited)
    cpu/usable_count    CPUs the process may use (Linux, only if fewer than the machine has)
    proc/rss_mb         resident memory of the tracked process
    gpu/util            GPU utilisation, percent
    gpu/vram_used_mb    dedicated GPU memory in use, whole adapter
    gpu/vram_total_mb   dedicated GPU memory installed
    gpu/vram_shared_mb  shared (system) memory used by the GPU
    proc/vram_mb        dedicated GPU memory used by the tracked process
    proc/gpu_util       GPU utilisation attributable to the tracked process
    gpu/temp_c          GPU temperature
    gpu/power_w         GPU power draw
    gpu/temp_hotspot_c  GPU hotspot (junction) temperature (AMD: ADL, and sysfs on Linux)
    gpu/temp_mem_c      GPU memory temperature (AMD: ADL, and sysfs on Linux)
    gpu/fan_rpm         GPU fan RPM (AMD ADL)
    gpu/fan_pct         GPU fan percentage
    gpu/clock_mhz       GPU graphics clock
    gpu/mem_clock_mhz   GPU memory clock

A probe returns only the keys it can measure. `metrics.py` lists all labels
and units, including ADL regulator temperatures and voltages.
"""

from __future__ import annotations


class Probe:
    """Base class for telemetry probes."""

    name: str = "probe"

    def available(self) -> bool:
        """True if this probe works on this machine. Must not raise."""
        return False

    def sample(self, pid: int | None = None) -> dict[str, float]:
        """One reading. `pid` is the training process, for per-process metrics.

        Must not raise. Returns an empty dict if nothing could be read.
        """
        return {}

    def close(self) -> None:
        """Release any operating-system handles."""
