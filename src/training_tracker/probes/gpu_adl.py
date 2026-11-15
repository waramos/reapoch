"""AMD Windows sensors through the read-only ADL PMLog query.

The first answering display entry wins. Entries are grouped by PCI location;
if multiple cards answer, prefer the hardware probe's GPU name. Identical names
and missing PCI identities cannot reliably identify a training process's card.
Selection is fixed at startup and is independent of PDH's process selection.
"""

from __future__ import annotations

import ctypes as C
import sys

from ._dll import system_dll
from .base import Probe

# ADL_PMLOG_SENSORS in the SDK's adl_defines.h. Values are supplied in
# MHz, degrees C, watts, RPM, percent and millivolts; no estimates are used.
SENSORS = {
    1: "gpu/clock_mhz",  # ADL_PMLOG_CLK_GFXCLK
    2: "gpu/mem_clock_mhz",  # ADL_PMLOG_CLK_MEMCLK
    8: "gpu/temp_c",  # ADL_PMLOG_TEMPERATURE_EDGE
    9: "gpu/temp_mem_c",  # ADL_PMLOG_TEMPERATURE_MEM
    10: "gpu/temp_vrvddc_c",  # ADL_PMLOG_TEMPERATURE_VRVDDC
    11: "gpu/temp_vrmvdd_c",  # ADL_PMLOG_TEMPERATURE_VRMVDD
    14: "gpu/fan_rpm",  # ADL_PMLOG_FAN_RPM
    15: "gpu/fan_pct",  # ADL_PMLOG_FAN_PERCENTAGE
    16: "gpu/soc_voltage_mv",  # ADL_PMLOG_SOC_VOLTAGE
    21: "gpu/gfx_voltage_mv",  # ADL_PMLOG_GFX_VOLTAGE
    22: "gpu/mem_voltage_mv",  # ADL_PMLOG_MEM_VOLTAGE
    23: "gpu/power_w",  # ADL_PMLOG_ASIC_POWER (whole chip, not board)
    24: "gpu/temp_vrsoc_c",  # ADL_PMLOG_TEMPERATURE_VRSOC
    25: "gpu/temp_vrmvdd0_c",  # ADL_PMLOG_TEMPERATURE_VRMVDD0
    26: "gpu/temp_vrmvdd1_c",  # ADL_PMLOG_TEMPERATURE_VRMVDD1
    27: "gpu/temp_hotspot_c",  # ADL_PMLOG_TEMPERATURE_HOTSPOT
}


class _Sensor(C.Structure):
    _fields_ = [("supported", C.c_int), ("value", C.c_int)]


class _PMLog(C.Structure):
    # ADLPMLogDataOutput, ADL_PMLOG_MAX_SENSORS = 256.
    _fields_ = [("size", C.c_int), ("sensors", _Sensor * 256)]


class _Adapter(C.Structure):
    # Windows AdapterInfo from adl_structures.h; ADL_MAX_PATH = 256.
    _fields_ = [
        ("size", C.c_int),
        ("index", C.c_int),
        ("udid", C.c_char * 256),
        ("bus", C.c_int),
        ("device", C.c_int),
        ("function", C.c_int),
        ("vendor", C.c_int),
        ("name", C.c_char * 256),
        ("display", C.c_char * 256),
        ("present", C.c_int),
        ("exist", C.c_int),
        ("driver", C.c_char * 256),
        ("driver_ext", C.c_char * 256),
        ("pnp", C.c_char * 256),
        ("os_index", C.c_int),
    ]


_ALLOC = C.CFUNCTYPE(C.c_void_p, C.c_int)


def _load_library():
    dll = C.CDLL(system_dll("atiadlxx.dll"))
    vp = C.c_void_p
    signatures = {
        "ADL2_Main_Control_Create": [_ALLOC, C.c_int, C.POINTER(vp)],
        "ADL2_Main_Control_Destroy": [vp],
        "ADL2_Adapter_NumberOfAdapters_Get": [vp, C.POINTER(C.c_int)],
        "ADL2_Adapter_AdapterInfo_Get": [vp, C.POINTER(_Adapter), C.c_int],
        "ADL2_New_QueryPMLogData_Get": [vp, C.c_int, C.POINTER(_PMLog)],
    }
    for name, args in signatures.items():
        function = getattr(dll, name)
        function.argtypes = args
        function.restype = C.c_int
    return dll


class AdlGpuProbe(Probe):
    """Cached availability; one sensor query per sample, without retries."""

    name = "gpu_adl"

    def __init__(self, library=None) -> None:
        self._dll = None
        self._context = C.c_void_p()
        self._buffers = []
        self._allocate = _ALLOC(self._malloc)
        self.adapter_index: int | None = None
        self.selection_rule: str | None = None
        self.ambiguous = False
        if library is None and sys.platform != "win32":
            return
        try:
            self._dll = library if library is not None else _load_library()
            if self._dll.ADL2_Main_Control_Create(self._allocate, 1, C.byref(self._context)):
                self.close()
                return
            self._select_adapter()
        except Exception:
            self.close()
        if self.adapter_index is None:
            self.close()

    def _malloc(self, size):
        try:
            buffer = C.create_string_buffer(size)
            self._buffers.append(buffer)
            return C.cast(buffer, C.c_void_p).value
        except Exception:
            return None

    def _query(self, index):
        output = _PMLog()
        output.size = C.sizeof(output)
        if self._dll.ADL2_New_QueryPMLogData_Get(self._context, index, C.byref(output)):
            return {}
        reading = {
            key: float(output.sensors[i].value)
            for i, key in SENSORS.items()
            if output.sensors[i].supported
        }
        # Some cards mark a temperature sensor as supported and then report
        # zero for it. A part of a running card is not at 0 degrees, so that is
        # an absent sensor, and recording it would draw a line along the axis.
        return {
            key: value
            for key, value in reading.items()
            if not (key.startswith("gpu/temp_") and value <= 0)
        }

    def _select_adapter(self):
        count = C.c_int()
        if self._dll.ADL2_Adapter_NumberOfAdapters_Get(self._context, C.byref(count)):
            return
        if not 0 < count.value <= 256:
            return
        adapters = (_Adapter * count.value)()
        for adapter in adapters:
            adapter.size = C.sizeof(_Adapter)
        if self._dll.ADL2_Adapter_AdapterInfo_Get(self._context, adapters, C.sizeof(adapters)):
            return
        answering = []
        for adapter in adapters:
            try:
                if self._query(adapter.index):
                    answering.append(adapter)
            except Exception:
                continue
        if not answering:
            return
        cards = {(a.bus, a.device, a.function) for a in answering}
        self.ambiguous = len(cards) > 1 or any(min(card) < 0 for card in cards)
        chosen = answering[0]
        self.selection_rule = "first_answering"
        if self.ambiguous:
            # The hardware probe uses this same registry query, without its slow
            # CPU/OS inventory or a dependency on the user's settings/cache.
            from .gpu_windows import gpu_static_info

            name = str(gpu_static_info().get("name", "")).strip().casefold()
            for adapter in answering:
                if name and adapter.name.decode(errors="replace").strip().casefold() == name:
                    chosen = adapter
                    self.selection_rule = "hardware_name_ambiguous"
                    break
            else:
                self.selection_rule = "first_answering_ambiguous"
        self.adapter_index = chosen.index

    def available(self) -> bool:
        return self._dll is not None and self.adapter_index is not None

    def sample(self, pid: int | None = None) -> dict[str, float]:
        try:
            return self._query(self.adapter_index) if self.available() else {}
        except Exception:
            return {}

    def close(self) -> None:
        try:
            if self._dll is not None and self._context:
                self._dll.ADL2_Main_Control_Destroy(self._context)
        except Exception:
            pass
        self._context = C.c_void_p()
        self._dll = None
        self.adapter_index = None
        self._buffers.clear()
