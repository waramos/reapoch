"""Tests for the telemetry probes."""

from __future__ import annotations

import importlib
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from training_tracker.probes.cpu import CpuProbe
from training_tracker.probes.gpu_linux import LinuxAmdGpuProbe
from training_tracker.probes.gpu_windows import WindowsGpuProbe, parse_instance

MB = 1024**2


@pytest.mark.parametrize(
    "module",
    [
        "training_tracker.probes.cpu",
        "training_tracker.probes.gpu_windows",
        "training_tracker.probes.gpu_linux",
    ],
)
def test_modules_import(module: str) -> None:
    importlib.import_module(module)


def test_cpu_probe() -> None:
    probe = CpuProbe()
    assert probe.available()
    probe.sample(os.getpid())
    time.sleep(0.2)
    s = probe.sample(os.getpid())
    assert 0.0 <= s["cpu/util"] <= 100.0
    assert s["ram/total_mb"] > 0
    assert s["ram/used_mb"] > 0
    assert s["proc/rss_mb"] > 0
    assert all(isinstance(v, float) for v in s.values())
    probe.close()


def test_cpu_probe_without_pid_has_no_rss() -> None:
    assert "proc/rss_mb" not in CpuProbe().sample()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_windows_gpu_probe_live() -> None:
    probe = WindowsGpuProbe()
    try:
        if probe.available():
            time.sleep(0.2)
            s = probe.sample(os.getpid())
            assert isinstance(s, dict)
            assert all(isinstance(v, float) for v in s.values())
            assert s["gpu/vram_used_mb"] >= 0
    finally:
        probe.close()


def test_parse_instance_names() -> None:
    eng = parse_instance("pid_1234_luid_0x00000000_0x0000C5A1_phys_0_eng_2_engtype_3D")
    assert eng == {
        "pid": "1234",
        "luid": "0x00000000_0x0000c5a1",
        "phys": "0",
        "eng": "2",
        "engtype": "3D",
    }
    eng2 = parse_instance("pid_42_luid_0x00000000_0x0000C5A1_phys_0_eng_0_engtype_VideoDecode")
    assert eng2 is not None and eng2["engtype"] == "VideoDecode"

    proc = parse_instance("pid_99_luid_0x00000000_0x0000C5A1_phys_0")
    assert proc is not None
    assert proc["pid"] == "99" and proc["engtype"] is None

    adapter = parse_instance("luid_0x00000000_0x0000C5A1_phys_0")
    assert adapter is not None
    assert adapter["pid"] is None and adapter["luid"] == "0x00000000_0x0000c5a1"

    assert parse_instance("_Total") is None


@pytest.fixture
def windows_counters(monkeypatch):
    monkeypatch.setattr(WindowsGpuProbe, "_open", lambda self: None)
    monkeypatch.setattr("training_tracker.probes.gpu_windows.gpu_static_info", lambda: {})
    probe = WindowsGpuProbe()
    probe._pdh = SimpleNamespace(PdhCollectQueryData=lambda query: 0)
    probe._counters = {"engine": None, "proc_dedicated": None}
    monkeypatch.setattr(probe, "available", lambda: True)
    first = "luid_0x00000000_0x00000001_phys_0"
    second = "luid_0x00000000_0x00000002_phys_0"
    counters = {"dedicated": [(first, 900 * MB), (second, 100 * MB)]}
    monkeypatch.setattr(probe, "_read_array", lambda key: counters.get(key, []))
    return probe, counters, first, second


def test_windows_gpu_selects_and_keeps_process_memory_adapter(windows_counters):
    probe, counters, first, second = windows_counters
    counters["proc_dedicated"] = [(f"pid_42_{first}", MB), (f"pid_42_{second}", 20 * MB)]
    counters["engine"] = [(f"pid_42_{first}_eng_0_engtype_3D", 80.0)]
    assert probe.sample(42)["gpu/vram_used_mb"] == 100.0
    assert probe.selection_rule == "process_dedicated"
    counters["proc_dedicated"] = [(f"pid_42_{first}", 30 * MB)]
    result = probe.sample(42)
    assert result["gpu/vram_used_mb"] == 100.0
    assert result["proc/vram_mb"] == 0.0
    assert all(isinstance(value, float) for value in result.values())


def test_windows_gpu_fallback_is_replaced_when_process_appears(windows_counters):
    probe, counters, first, second = windows_counters
    for _ in range(3):
        assert probe.sample(42)["gpu/vram_used_mb"] == 900.0
        assert probe.selection_rule == "adapter_dedicated"
    counters["proc_dedicated"] = [(f"pid_42_{second}", 20 * MB)]
    assert probe.sample(42)["gpu/vram_used_mb"] == 100.0
    assert probe.selection_rule == "process_dedicated"


def test_windows_gpu_uses_process_activity_without_memory(windows_counters):
    probe, counters, first, second = windows_counters
    counters["proc_dedicated"] = [(f"pid_42_{first}", 0.0)]
    counters["engine"] = [(f"pid_42_{second}_eng_0_engtype_Compute", 25.0)]
    assert probe.sample(42)["proc/gpu_util"] == 25.0
    assert probe.selection_rule == "process_engine"
    counters["engine"] = []
    assert probe.sample(42)["gpu/vram_used_mb"] == 100.0
    assert probe.selection_rule == "process_engine"


def test_windows_gpu_without_pid_uses_current_adapter_memory(windows_counters):
    probe, counters, first, second = windows_counters
    counters["proc_dedicated"] = [(f"pid_42_{second}", 20 * MB)]
    assert probe.sample()["gpu/vram_used_mb"] == 900.0
    counters["dedicated"] = [(first, 10 * MB), (second, 100 * MB)]
    assert probe.sample()["gpu/vram_used_mb"] == 100.0
    assert probe.selection_rule == "adapter_dedicated"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")


def test_linux_amd_probe_fake_tree(tmp_path: Path) -> None:
    amd = tmp_path / "card1" / "device"
    _write(amd / "vendor", "0x1002\n")
    _write(amd / "gpu_busy_percent", "37\n")
    _write(amd / "mem_info_vram_used", f"{512 * MB}\n")
    _write(amd / "mem_info_vram_total", f"{8192 * MB}\n")
    _write(amd / "hwmon" / "hwmon3" / "temp1_input", "65000\n")
    _write(amd / "hwmon" / "hwmon3" / "power1_average", "120000000\n")

    other = tmp_path / "card0" / "device"
    _write(other / "vendor", "0x10de\n")
    _write(other / "gpu_busy_percent", "99\n")
    _write(other / "mem_info_vram_total", f"{16384 * MB}\n")

    probe = LinuxAmdGpuProbe(tmp_path)
    assert probe.available()
    s = probe.sample(pid=os.getpid())
    assert s == {
        "gpu/util": 37.0,
        "gpu/vram_used_mb": 512.0,
        "gpu/vram_total_mb": 8192.0,
        "gpu/temp_c": 65.0,
        "gpu/power_w": 120.0,
    }


def test_linux_amd_power_fallback(tmp_path: Path) -> None:
    dev = tmp_path / "card0" / "device"
    _write(dev / "vendor", "0x1002\n")
    _write(dev / "mem_info_vram_total", f"{MB}\n")
    _write(dev / "hwmon" / "hwmon0" / "power1_input", "30500000\n")
    s = LinuxAmdGpuProbe(tmp_path).sample()
    assert s["gpu/power_w"] == 30.5


def test_linux_amd_picks_largest_card(tmp_path: Path) -> None:
    for card, total in (("card0", 2048), ("card1", 16384)):
        dev = tmp_path / card / "device"
        _write(dev / "vendor", "0x1002\n")
        _write(dev / "mem_info_vram_total", f"{total * MB}\n")
    assert LinuxAmdGpuProbe(tmp_path).sample()["gpu/vram_total_mb"] == 16384.0


def test_nonexistent_sysfs_root(tmp_path: Path) -> None:
    probe = LinuxAmdGpuProbe(tmp_path / "does-not-exist")
    assert probe.available() is False
    assert probe.sample() == {}


def test_linux_amd_labelled_temperatures(tmp_path):
    dev = tmp_path / "card0" / "device"
    _write(dev / "vendor", "0x1002\n")
    hwmon = dev / "hwmon" / "hwmon0"
    for number, label, value in (
        (1, "mem", "78000"),
        (2, "edge", "65000"),
        (3, "junction", "91000"),
        (4, "other", "999000"),
    ):
        _write(hwmon / f"temp{number}_label", label)
        _write(hwmon / f"temp{number}_input", value)
    probe = LinuxAmdGpuProbe(tmp_path)
    assert probe.sample() == {"gpu/temp_c": 65, "gpu/temp_hotspot_c": 91, "gpu/temp_mem_c": 78}
    (hwmon / "temp3_input").unlink()
    assert "gpu/temp_hotspot_c" not in probe.sample()
    _write(hwmon / "temp1_input", "unreadable")
    assert "gpu/temp_mem_c" not in probe.sample()


def test_linux_amd_labels_without_an_edge_sensor_fall_back_to_the_first(tmp_path):
    dev = tmp_path / "card0" / "device"
    _write(dev / "vendor", "0x1002\n")
    hwmon = dev / "hwmon" / "hwmon0"
    _write(hwmon / "temp1_label", "junction")
    _write(hwmon / "temp1_input", "70000")
    assert LinuxAmdGpuProbe(tmp_path).sample() == {"gpu/temp_c": 70, "gpu/temp_hotspot_c": 70}


@pytest.mark.parametrize("reading", ["1234", "0", "invalid", None, "unreadable"])
def test_linux_amd_fan(tmp_path, monkeypatch, reading):
    dev = tmp_path / "card0" / "device"
    _write(dev / "vendor", "0x1002")
    fan = dev / "hwmon" / "hwmon0" / "fan1_input"
    fan.parent.mkdir(parents=True)
    if reading is not None:
        _write(fan, reading)
    if reading == "unreadable":
        original = Path.read_text

        def read_text(path, *args, **kwargs):
            if path == fan:
                raise PermissionError("unreadable sensor")
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", read_text)
    sample = LinuxAmdGpuProbe(tmp_path).sample()
    if reading in ("1234", "0"):
        assert sample["gpu/fan_rpm"] == float(reading)
    else:
        assert "gpu/fan_rpm" not in sample
