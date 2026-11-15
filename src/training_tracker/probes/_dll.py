"""Resolve vendor DLLs without searching the working directory."""

from __future__ import annotations

import ctypes
from pathlib import Path


def system_dll(name: str) -> str:
    kernel = ctypes.WinDLL("kernel32.dll", winmode=0x00000800)
    kernel.GetSystemDirectoryW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint]
    kernel.GetSystemDirectoryW.restype = ctypes.c_uint
    buffer = ctypes.create_unicode_buffer(32768)
    length = kernel.GetSystemDirectoryW(buffer, len(buffer))
    if not 0 < length < len(buffer):
        raise OSError("Cannot resolve the Windows system directory")
    return str(Path(buffer.value) / name)
