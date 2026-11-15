"""Windows GPU probe using PDH performance counters (the data Task Manager shows)."""

from __future__ import annotations

import ctypes
import re
import sys
from collections import defaultdict

from training_tracker.probes.base import Probe

_MB = 1024**2

_PDH_FMT_DOUBLE = 0x00000200
_PDH_MORE_DATA = 0x800007D2
_PDH_CSTATUS_VALID_DATA = 0
_PDH_CSTATUS_NEW_DATA = 1

_DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"

_PATH_ENGINE = r"\GPU Engine(*)\Utilization Percentage"
_PATH_ADAPTER_DEDICATED = r"\GPU Adapter Memory(*)\Dedicated Usage"
_PATH_ADAPTER_SHARED = r"\GPU Adapter Memory(*)\Shared Usage"
_PATH_PROCESS_DEDICATED = r"\GPU Process Memory(*)\Dedicated Usage"

# Covers all three instance-name shapes:
#   pid_1234_luid_0x00000000_0x0000C5A1_phys_0_eng_0_engtype_3D   (GPU Engine)
#   pid_1234_luid_0x00000000_0x0000C5A1_phys_0                    (GPU Process Memory)
#   luid_0x00000000_0x0000C5A1_phys_0                             (GPU Adapter Memory)
INSTANCE_RE = re.compile(
    r"^(?:pid_(?P<pid>\d+)_)?"
    r"luid_(?P<luid>0x[0-9A-Fa-f]+_0x[0-9A-Fa-f]+)"
    r"_phys_(?P<phys>\d+)"
    r"(?:_eng_(?P<eng>\d+)_engtype_(?P<engtype>.+))?$"
)


def parse_instance(name: str) -> dict[str, str | None] | None:
    """Parse a PDH GPU instance name; None if it does not match."""
    m = INSTANCE_RE.match(name.strip())
    if m is None:
        return None
    d = m.groupdict()
    d["luid"] = str(d["luid"]).lower()
    return d


class _CounterValue(ctypes.Structure):
    _fields_ = [("CStatus", ctypes.c_uint32), ("doubleValue", ctypes.c_double)]


class _CounterItem(ctypes.Structure):
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _CounterValue)]


def _load_pdh():
    pdh = ctypes.WinDLL("pdh")  # type: ignore[attr-defined]
    vp = ctypes.c_void_p
    pdh.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(vp)]
    pdh.PdhOpenQueryW.restype = ctypes.c_uint32
    pdh.PdhAddEnglishCounterW.argtypes = [
        vp,
        ctypes.c_wchar_p,
        ctypes.c_size_t,
        ctypes.POINTER(vp),
    ]
    pdh.PdhAddEnglishCounterW.restype = ctypes.c_uint32
    pdh.PdhCollectQueryData.argtypes = [vp]
    pdh.PdhCollectQueryData.restype = ctypes.c_uint32
    pdh.PdhGetFormattedCounterArrayW.argtypes = [
        vp,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        vp,
    ]
    pdh.PdhGetFormattedCounterArrayW.restype = ctypes.c_uint32
    pdh.PdhCloseQuery.argtypes = [vp]
    pdh.PdhCloseQuery.restype = ctypes.c_uint32
    return pdh


def _display_subkeys():
    """Yield (name, driver, memory_bytes) for each display-class registry subkey."""
    import winreg  # type: ignore[import-not-found]

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS) as cls:
        i = 0
        while True:
            try:
                sub = winreg.EnumKey(cls, i)
            except OSError:
                break
            i += 1
            if not (sub.isdigit() and len(sub) == 4):
                continue
            try:
                with winreg.OpenKey(cls, sub) as k:
                    try:
                        mem = int(winreg.QueryValueEx(k, "HardwareInformation.qwMemorySize")[0])
                    except (OSError, ValueError, TypeError):
                        mem = 0
                    try:
                        desc = str(winreg.QueryValueEx(k, "DriverDesc")[0])
                    except OSError:
                        desc = ""
                    try:
                        ver = str(winreg.QueryValueEx(k, "DriverVersion")[0])
                    except OSError:
                        ver = ""
            except OSError:
                continue
            yield desc, ver, mem


def gpu_static_info() -> dict:
    """Return {"name", "driver", "vram_total_mb"} for the largest-memory GPU, or {}."""
    if sys.platform != "win32":
        return {}
    try:
        best = None
        for desc, ver, mem in _display_subkeys():
            if mem > 0 and (best is None or mem > best[2]):
                best = (desc, ver, mem)
        if best is None:
            return {}
        return {"name": best[0], "driver": best[1], "vram_total_mb": best[2] / _MB}
    except Exception:
        return {}


class WindowsGpuProbe(Probe):
    """GPU utilisation and VRAM via PDH counters; per-process values when pid is given.

    `selection_rule` is process_dedicated, process_engine, adapter_dedicated,
    or None before a choice; a process-selected adapter stays fixed for this probe.
    """

    name = "gpu_windows"

    def __init__(self) -> None:
        self._pdh = None
        self._query = ctypes.c_void_p()
        self._counters: dict[str, ctypes.c_void_p] = {}
        self._ok = False
        self._vram_total_mb: float | None = None
        self._process_luid: str | None = None
        self.selection_rule: str | None = None
        if sys.platform != "win32":
            return
        try:
            self._vram_total_mb = gpu_static_info().get("vram_total_mb")
        except Exception:
            self._vram_total_mb = None
        try:
            self._open()
        except Exception:
            self._ok = False

    def _open(self) -> None:
        pdh = _load_pdh()
        if pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._query)) != 0:
            return
        self._pdh = pdh
        paths = {
            "engine": _PATH_ENGINE,
            "dedicated": _PATH_ADAPTER_DEDICATED,
            "shared": _PATH_ADAPTER_SHARED,
            "proc_dedicated": _PATH_PROCESS_DEDICATED,
        }
        for key, path in paths.items():
            handle = ctypes.c_void_p()
            if pdh.PdhAddEnglishCounterW(self._query, path, 0, ctypes.byref(handle)) == 0:
                self._counters[key] = handle
        self._ok = "dedicated" in self._counters
        if self._ok:
            # Rate counters need a baseline collection.
            pdh.PdhCollectQueryData(self._query)

    def available(self) -> bool:
        return sys.platform == "win32" and self._ok

    def _read_array(self, key: str) -> list[tuple[str, float]]:
        """Read one wildcard counter; returns (instance, value) for valid entries."""
        pdh = self._pdh
        counter = self._counters.get(key)
        if pdh is None or counter is None:
            return []
        size = ctypes.c_uint32(0)
        count = ctypes.c_uint32(0)
        status = pdh.PdhGetFormattedCounterArrayW(
            counter, _PDH_FMT_DOUBLE, ctypes.byref(size), ctypes.byref(count), None
        )
        if status != _PDH_MORE_DATA or size.value == 0:
            return []
        buf = ctypes.create_string_buffer(size.value)
        status = pdh.PdhGetFormattedCounterArrayW(
            counter, _PDH_FMT_DOUBLE, ctypes.byref(size), ctypes.byref(count), buf
        )
        if status != 0:
            return []
        items = ctypes.cast(buf, ctypes.POINTER(_CounterItem))
        out: list[tuple[str, float]] = []
        for i in range(count.value):
            item = items[i]
            if item.FmtValue.CStatus not in (_PDH_CSTATUS_VALID_DATA, _PDH_CSTATUS_NEW_DATA):
                continue
            if item.szName is None:
                continue
            out.append((item.szName, float(item.FmtValue.doubleValue)))
        return out

    @staticmethod
    def _engine_util(entries, luid: str, pid: int | None) -> float:
        per_type: dict[str, float] = defaultdict(float)
        for inst, val in entries:
            p = parse_instance(inst)
            if p is None or p["luid"] != luid or p["engtype"] is None:
                continue
            if pid is not None and p["pid"] != str(pid):
                continue
            per_type[str(p["engtype"])] += val
        if not per_type:
            return 0.0
        return max(0.0, min(100.0, max(per_type.values())))

    def sample(self, pid: int | None = None) -> dict[str, float]:
        out: dict[str, float] = {}
        try:
            if not self.available() or self._pdh is None:
                return out
            if self._pdh.PdhCollectQueryData(self._query) != 0:
                return out

            dedicated: dict[str, float] = {}
            for inst, val in self._read_array("dedicated"):
                p = parse_instance(inst)
                if p is not None:
                    dedicated[str(p["luid"])] = dedicated.get(str(p["luid"]), 0.0) + val
            engine = self._read_array("engine")
            process_memory: dict[str, float] = defaultdict(float)
            if pid is not None:
                for inst, val in self._read_array("proc_dedicated"):
                    p = parse_instance(inst)
                    if p is not None and p["pid"] == str(pid):
                        process_memory[str(p["luid"])] += val
            luid = self._process_luid
            if luid is None and process_memory and max(process_memory.values()) > 0:
                luid = max(process_memory, key=process_memory.get)
                self.selection_rule = "process_dedicated"
                self._process_luid = luid
            if luid is None and pid is not None:
                activity: dict[str, float] = defaultdict(float)
                for inst, val in engine:
                    p = parse_instance(inst)
                    if p is not None and p["pid"] == str(pid) and p["engtype"] is not None:
                        activity[str(p["luid"])] += max(0.0, val)
                if activity and max(activity.values()) > 0:
                    luid = max(activity, key=activity.get)
                    self.selection_rule = "process_engine"
                    self._process_luid = luid
            if luid is None:
                if not dedicated:
                    return out
                luid = max(dedicated, key=dedicated.get)
                self.selection_rule = "adapter_dedicated"
            if luid in dedicated:
                out["gpu/vram_used_mb"] = dedicated[luid] / _MB

            if self._vram_total_mb:
                out["gpu/vram_total_mb"] = float(self._vram_total_mb)

            shared = 0.0
            have_shared = False
            for inst, val in self._read_array("shared"):
                p = parse_instance(inst)
                if p is not None and p["luid"] == luid:
                    shared += val
                    have_shared = True
            if have_shared:
                out["gpu/vram_shared_mb"] = shared / _MB

            if engine or "engine" in self._counters:
                out["gpu/util"] = self._engine_util(engine, luid, None)
                if pid is not None:
                    out["proc/gpu_util"] = self._engine_util(engine, luid, pid)

            if pid is not None and "proc_dedicated" in self._counters:
                out["proc/vram_mb"] = process_memory.get(luid, 0.0) / _MB
        except Exception:
            return out
        return out

    def close(self) -> None:
        try:
            if self._pdh is not None and self._query:
                self._pdh.PdhCloseQuery(self._query)
        except Exception:
            pass
        self._pdh = None
        self._counters = {}
        self._ok = False
