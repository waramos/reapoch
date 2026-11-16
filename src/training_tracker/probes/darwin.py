"""Unprivileged macOS CPU and memory readings."""

from __future__ import annotations

import ctypes

from .base import Probe
from .hardware_darwin import sysctl

_MB = 1024**2


class DarwinCalls:
    """Small libSystem seam so tests need no macOS host."""

    def __init__(self):
        self.lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        self.lib.mach_host_self.restype = ctypes.c_uint
        self.lib.host_statistics.argtypes = [
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint),
        ]
        self.lib.host_statistics64.argtypes = self.lib.host_statistics.argtypes
        self.lib.proc_pidinfo.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        self.lib.proc_pidinfo.restype = ctypes.c_int
        self.lib.mach_port_deallocate.argtypes = [ctypes.c_uint, ctypes.c_uint]

    def statistics(self, flavour, size, wide=False, needed=4):
        values = (ctypes.c_uint32 * size)()
        count = ctypes.c_uint(size)
        host = self.lib.mach_host_self()
        try:
            call = self.lib.host_statistics64 if wide else self.lib.host_statistics
            if call(host, flavour, values, ctypes.byref(count)):
                raise OSError("host statistics failed")
            # The kernel says how many words it filled. Only the leading
            # `needed` are read, so an older, shorter structure is still usable.
            if count.value < needed:
                raise OSError("short host statistics reading")
            return values
        finally:
            task = ctypes.c_uint.in_dll(self.lib, "mach_task_self_").value
            self.lib.mach_port_deallocate(task, host)

    def cpu(self):
        user, system, idle, nice = self.statistics(3, 4)
        return user + system + nice, user + system + idle + nice

    def ram(self):
        total = int.from_bytes(sysctl("hw.memsize"), "little")
        page = int.from_bytes(sysctl("hw.pagesize"), "little")
        # The first four VM_STATISTICS64 fields are page counts. Inactive
        # pages are reclaimable; this is not the Activity Monitor pressure metric.
        vm = self.statistics(4, 38, wide=True)
        return max(0, total - (vm[0] + vm[2]) * page), total

    def rss(self, pid):
        # PROC_PIDTASKINFO starts with virtual_size and resident_size (uint64).
        data = (ctypes.c_uint64 * 12)()
        if self.lib.proc_pidinfo(pid, 4, 0, data, ctypes.sizeof(data)) != ctypes.sizeof(data):
            raise OSError("process task info unavailable")
        return data[1]


class DarwinProbe(Probe):
    name = "cpu"

    def __init__(self, calls=None):
        self._calls = calls
        self._prev = None
        if calls is None:
            try:
                self._calls = DarwinCalls()
            except Exception:
                pass
        try:
            self._prev = self._calls.cpu()
        except Exception:
            pass

    def available(self):
        return self._calls is not None

    def sample(self, pid=None):
        out = {}
        try:
            current = self._calls.cpu()
            previous, self._prev = self._prev, current
            if previous is not None and current[1] > previous[1]:
                out["cpu/util"] = max(
                    0.0, min(100.0, 100 * (current[0] - previous[0]) / (current[1] - previous[1]))
                )
        except Exception:
            pass
        try:
            used, total = self._calls.ram()
            out.update({"ram/used_mb": used / _MB, "ram/total_mb": total / _MB})
        except Exception:
            pass
        if pid is not None:
            try:
                out["proc/rss_mb"] = self._calls.rss(int(pid)) / _MB
            except Exception:
                pass
        return out
