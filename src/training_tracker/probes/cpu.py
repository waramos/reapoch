"""CPU, system memory and per-process memory probe (Windows and Linux)."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

from training_tracker.probes.base import Probe

_MB = 1024**2
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def linux_limits(
    proc_root: Path = Path("/proc"), cgroup_root: Path = Path("/sys/fs/cgroup")
) -> dict[str, float]:
    """What a container or an affinity mask allows this process, where that is less
    than the machine has.

    `ram/limit_mb` and `ram/cgroup_used_mb` are the cgroup's memory limit and
    use; `cpu/usable_count` is the number of CPUs the process may use. Each is
    present only when there is a limit: on an unrestricted machine they would
    be one more constant in every sample. The machine's own numbers
    (`ram/total_mb`, `cpu/util`) are reported beside them, unchanged.
    """
    return _only_restrictions(_linux_limits(proc_root, cgroup_root))


def _only_restrictions(out: dict[str, float]) -> dict[str, float]:
    total = os.cpu_count()
    if total is not None and out.get("cpu/usable_count", 0.0) >= total:
        del out["cpu/usable_count"]
    return out


def _linux_limits(proc_root: Path, cgroup_root: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        out["cpu/usable_count"] = float(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError, ValueError):
        pass
    try:
        lines = (proc_root / "self/cgroup").read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return out
    for line in lines:
        try:
            _, controllers, relative = line.split(":", 2)
            parts = Path(relative.lstrip("/")).parts
            if ".." in parts:
                continue
            v2 = not controllers
            for controller in ("memory", "cpu"):
                if not v2 and controller not in controllers.split(","):
                    continue
                base = cgroup_root if v2 else cgroup_root / controllers
                directory = base.joinpath(*parts)
                try:
                    if controller == "memory":
                        limit = int(
                            (
                                directory / ("memory.max" if v2 else "memory.limit_in_bytes")
                            ).read_text(encoding="utf-8")
                        )
                        if 0 < limit < 2**60:
                            out["ram/limit_mb"] = limit / _MB
                            try:
                                used = int(
                                    (
                                        directory
                                        / ("memory.current" if v2 else "memory.usage_in_bytes")
                                    ).read_text(encoding="utf-8")
                                )
                                if used >= 0:
                                    out["ram/cgroup_used_mb"] = used / _MB
                            except (OSError, ValueError):
                                pass
                    else:
                        if v2:
                            quota, period = (
                                (directory / "cpu.max").read_text(encoding="utf-8").split()
                            )
                        else:
                            quota = (directory / "cpu.cfs_quota_us").read_text(encoding="utf-8")
                            period = (directory / "cpu.cfs_period_us").read_text(encoding="utf-8")
                        count = int(quota) / int(period)
                        if count > 0:
                            out["cpu/usable_count"] = min(out.get("cpu/usable_count", count), count)
                except (OSError, ValueError, ZeroDivisionError):
                    pass
        except ValueError:
            continue
    return out


class _FILETIME(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint32), ("hi", ctypes.c_uint32)]

    def value(self) -> int:
        return (self.hi << 32) | self.lo


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class CpuProbe(Probe):
    """System CPU utilisation, RAM, and optional process resident memory."""

    name = "cpu"

    def __init__(
        self, proc_root: Path = Path("/proc"), cgroup_root: Path = Path("/sys/fs/cgroup")
    ) -> None:
        self._proc_root = proc_root
        self._cgroup_root = cgroup_root
        self._prev: tuple[int, int] | None = None  # (busy, total)
        self._k32 = None
        if sys.platform == "win32":
            try:
                self._k32 = self._setup_kernel32()
            except Exception:
                self._k32 = None
        # Prime the delta so the first real sample can report utilisation.
        try:
            self._cpu_util()
        except Exception:
            pass

    # ---- Windows helpers -------------------------------------------------
    @staticmethod
    def _setup_kernel32():
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        ft_p = ctypes.POINTER(_FILETIME)
        k32.GetSystemTimes.argtypes = [ft_p, ft_p, ft_p]
        k32.GetSystemTimes.restype = ctypes.c_int
        k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
        k32.GlobalMemoryStatusEx.restype = ctypes.c_int
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int
        k32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.c_uint32,
        ]
        k32.K32GetProcessMemoryInfo.restype = ctypes.c_int
        return k32

    # ---- CPU -------------------------------------------------------------
    def _read_cpu_counters(self) -> tuple[int, int] | None:
        """Return cumulative (busy, total) ticks, or None."""
        if sys.platform == "win32":
            if self._k32 is None:
                return None
            idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
            if not self._k32.GetSystemTimes(
                ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
            ):
                return None
            total = kernel.value() + user.value()  # kernel time includes idle
            return total - idle.value(), total
        with open("/proc/stat", encoding="ascii") as f:
            parts = f.readline().split()
        vals = [int(x) for x in parts[1:9]]  # user nice system idle iowait irq softirq steal
        idle = vals[3] + vals[4]
        total = sum(vals)
        return total - idle, total

    def _cpu_util(self) -> float | None:
        cur = self._read_cpu_counters()
        if cur is None:
            return None
        prev, self._prev = self._prev, cur
        if prev is None:
            return None
        dtotal = cur[1] - prev[1]
        if dtotal <= 0:
            return None
        return max(0.0, min(100.0, 100.0 * (cur[0] - prev[0]) / dtotal))

    # ---- memory ----------------------------------------------------------
    def _ram(self) -> tuple[float, float] | None:
        """Return (used_mb, total_mb)."""
        if sys.platform == "win32":
            if self._k32 is None:
                return None
            st = _MemoryStatusEx()
            st.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if not self._k32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return None
            return (st.ullTotalPhys - st.ullAvailPhys) / _MB, st.ullTotalPhys / _MB
        info: dict[str, int] = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    info[key] = int(rest.split()[0]) * 1024
                if len(info) == 2:
                    break
        if "MemTotal" not in info or "MemAvailable" not in info:
            return None
        return (info["MemTotal"] - info["MemAvailable"]) / _MB, info["MemTotal"] / _MB

    def _rss(self, pid: int) -> float | None:
        if sys.platform == "win32":
            if self._k32 is None:
                return None
            h = self._k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, 0, pid)
            if not h:
                return None
            try:
                pmc = _ProcessMemoryCounters()
                pmc.cb = ctypes.sizeof(_ProcessMemoryCounters)
                if not self._k32.K32GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                    return None
                return pmc.WorkingSetSize / _MB
            finally:
                self._k32.CloseHandle(h)
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024 / _MB
        return None

    # ---- Probe API -------------------------------------------------------
    def available(self) -> bool:
        return sys.platform == "win32" or sys.platform.startswith("linux")

    def sample(self, pid: int | None = None) -> dict[str, float]:
        out: dict[str, float] = {}
        try:
            util = self._cpu_util()
            if util is not None:
                out["cpu/util"] = float(util)
        except Exception:
            pass
        try:
            ram = self._ram()
            if ram is not None:
                out["ram/used_mb"] = float(ram[0])
                out["ram/total_mb"] = float(ram[1])
        except Exception:
            pass
        if sys.platform.startswith("linux"):
            out.update(linux_limits(self._proc_root, self._cgroup_root))
        if pid is not None:
            try:
                rss = self._rss(int(pid))
                if rss is not None:
                    out["proc/rss_mb"] = float(rss)
            except Exception:
                pass
        return out
