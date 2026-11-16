"""Best-effort macOS hardware description, without privileged queries."""

from __future__ import annotations

import ctypes
import platform
from typing import Any


def sysctl(name: str) -> bytes:
    """Read a named sysctl value from libSystem."""
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    query = libc.sysctlbyname
    query.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    query.restype = ctypes.c_int
    size = ctypes.c_size_t()
    if query(name.encode("ascii"), None, ctypes.byref(size), None, 0):
        raise OSError(ctypes.get_errno(), "sysctl size query failed")
    buffer = ctypes.create_string_buffer(size.value)
    if query(name.encode("ascii"), buffer, ctypes.byref(size), None, 0):
        raise OSError(ctypes.get_errno(), "sysctl query failed")
    return buffer.raw[: size.value]


def darwin_info(query=sysctl, version=platform.mac_ver) -> dict[str, Any]:
    info: dict[str, Any] = {}
    for name, key, text in (
        ("machdep.cpu.brand_string", "cpu", True),
        ("hw.logicalcpu", "cpu_threads", False),
        ("hw.memsize", "ram_bytes", False),
    ):
        try:
            raw = query(name)
            info[key] = raw.rstrip(b"\0").decode("utf-8") if text else int.from_bytes(raw, "little")
        except Exception:
            pass
    if "ram_bytes" in info:
        info["ram_gb"] = round(info.pop("ram_bytes") / 1024**3)
    if info.get("cpu"):
        info["gpu"] = f"{info['cpu']} integrated GPU"
    try:
        release = version()[0]
        if release:
            info.update(os_name="macOS", os_build=release, gpu_driver=release)
    except Exception:
        pass
    return info
