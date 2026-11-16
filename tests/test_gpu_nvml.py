"""NVML behaviour without NVIDIA hardware or an installed driver."""

import ctypes as C

import pytest

from training_tracker.probes import gpu_nvml as nvml


class Library:
    def __init__(self):
        self.closed = 0
        self.fail = set()
        self.processes = [(42, 12 * 1024**2)]
        self.uuids = [b"GPU-aaaa", b"GPU-bbbb"]

    def nvmlInit_v2(self):
        return 0

    def nvmlShutdown(self):
        self.closed += 1
        return 0

    def nvmlDeviceGetCount_v2(self, count):
        count._obj.value = len(self.uuids)
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, index, handle):
        handle._obj.value = index + 1
        return 0

    def nvmlDeviceGetUUID(self, handle, buffer, length):
        buffer.value = self.uuids[handle.value - 1]
        return 0

    def nvmlDeviceGetPciInfo_v3(self, handle, pci):
        pci._obj.bus = 3 - handle.value
        return 0

    def nvmlDeviceGetUtilizationRates(self, handle, value):
        value._obj.gpu = 35
        return 0

    def nvmlDeviceGetMemoryInfo(self, handle, value):
        value._obj.used, value._obj.total = 100 * 1024**2, 8192 * 1024**2
        return 0

    def nvmlDeviceGetTemperature(self, handle, sensor, value):
        assert sensor == 0
        value._obj.value = 54
        return 1 if "temp" in self.fail else 0

    def nvmlDeviceGetPowerUsage(self, handle, value):
        value._obj.value = 125500
        return 0

    def nvmlDeviceGetFanSpeed(self, handle, value):
        if "fan" in self.fail:
            raise OSError("unsupported")
        value._obj.value = 25
        return 0

    def nvmlDeviceGetClockInfo(self, handle, kind, value):
        value._obj.value = {0: 1500, 2: 5000}[kind]
        return 0

    def nvmlDeviceGetComputeRunningProcesses_v3(self, handle, count, output):
        count._obj.value = len(self.processes)
        if output is None:
            return 7 if self.processes else 0
        for item, (pid, memory) in zip(output, self.processes, strict=True):
            item.pid, item.usedGpuMemory = pid, memory
        return 0


@pytest.fixture(autouse=True)
def clean_cuda_environment(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)


def test_every_successful_sensor_and_process_memory():
    probe = nvml.NvmlGpuProbe(Library())
    assert probe.available()
    assert probe.device_index == 0
    assert probe.selection_rule == "nvml_index_zero"
    assert probe.sample(42) == {
        "gpu/util": 35.0,
        "gpu/vram_used_mb": 100.0,
        "gpu/vram_total_mb": 8192.0,
        "gpu/temp_c": 54.0,
        "gpu/power_w": 125.5,
        "gpu/fan_pct": 25.0,
        "gpu/clock_mhz": 1500.0,
        "gpu/mem_clock_mhz": 5000.0,
        "proc/vram_mb": 12.0,
    }
    assert C.sizeof(nvml._Process) == 24
    assert C.sizeof(nvml._Pci) == 68


def test_failed_calls_preserve_other_readings():
    library = Library()
    library.fail = {"temp", "fan"}
    reading = nvml.NvmlGpuProbe(library).sample(42)
    assert "gpu/temp_c" not in reading and "gpu/fan_pct" not in reading
    assert reading["gpu/power_w"] == 125.5
    assert reading["proc/vram_mb"] == 12.0


@pytest.mark.parametrize("processes", [[], [(9, 1024)], [(42, 2**64 - 1)]])
def test_absent_or_unavailable_process_memory_is_omitted(processes):
    library = Library()
    library.processes = processes
    assert "proc/vram_mb" not in nvml.NvmlGpuProbe(library).sample(42)


def test_zero_process_memory_is_a_real_reading():
    library = Library()
    library.processes = [(42, 0)]
    assert nvml.NvmlGpuProbe(library).sample(42)["proc/vram_mb"] == 0.0
    assert "proc/vram_mb" not in nvml.NvmlGpuProbe(library).sample()


def test_missing_library_is_checked_once(monkeypatch):
    calls = []

    def missing():
        calls.append(1)
        raise OSError("missing")

    monkeypatch.setattr(nvml, "_load_library", missing)
    probe = nvml.NvmlGpuProbe()
    for _ in range(3):
        assert not probe.available()
        assert probe.sample(42) == {}
    assert len(calls) == 1


@pytest.mark.parametrize("mask", ["", "-1", "MIG-test", "5", "GPU-missing", "GPU-"])
def test_unresolvable_masks_disable_probe_and_release_library(monkeypatch, mask):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    library = Library()
    probe = nvml.NvmlGpuProbe(library)
    assert not probe.available()
    probe.close()
    assert library.closed == 1


def test_uuid_prefix_selects_first_visible_device(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bb,GPU-aa")
    probe = nvml.NvmlGpuProbe(Library())
    assert probe.device_index == 1
    assert probe.selection_rule == "cuda_uuid"


def test_numeric_mask_does_not_assume_nvml_and_cuda_orders_match(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    probe = nvml.NvmlGpuProbe(Library())
    assert not probe.available()
    assert probe.selection_rule == "cuda_numeric_order_ambiguous"


def test_numeric_mask_uses_pci_order(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    probe = nvml.NvmlGpuProbe(Library())
    assert probe.device_index == 1
    assert probe.selection_rule == "cuda_pci_bus_order"


def test_numeric_mask_with_one_device(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    library = Library()
    library.uuids = [b"GPU-aaaa"]
    probe = nvml.NvmlGpuProbe(library)
    assert probe.device_index == 0
    assert probe.selection_rule == "cuda_single_device"


def test_close_is_idempotent():
    library = Library()
    probe = nvml.NvmlGpuProbe(library)
    probe.close()
    probe.close()
    assert library.closed == 1
    assert probe.sample() == {}


@pytest.mark.parametrize("count", [4097, 2**32 - 1])
def test_process_query_does_not_allocate_unbounded_buffers(count):
    library = Library()
    calls = []

    def process_query(handle, size, output):
        calls.append(output)
        size._obj.value = count
        return 7

    library.nvmlDeviceGetComputeRunningProcesses_v3 = process_query
    reading = nvml.NvmlGpuProbe(library).sample(42)
    assert calls == [None]
    assert "proc/vram_mb" not in reading
    assert reading["gpu/temp_c"] == 54.0


def test_growing_process_list_is_not_retried_in_a_loop():
    library = Library()
    calls = []

    def process_query(handle, count, output):
        calls.append(output)
        count._obj.value = 1 if output is None else 2
        return 7

    library.nvmlDeviceGetComputeRunningProcesses_v3 = process_query
    assert "proc/vram_mb" not in nvml.NvmlGpuProbe(library).sample(42)
    assert len(calls) == 2


def test_process_query_uses_v2_when_v3_is_missing():
    library = Library()
    library.nvmlDeviceGetComputeRunningProcesses_v2 = (
        library.nvmlDeviceGetComputeRunningProcesses_v3
    )
    library.nvmlDeviceGetComputeRunningProcesses_v3 = None
    assert nvml.NvmlGpuProbe(library).sample(42)["proc/vram_mb"] == 12.0


def test_graphics_process_memory_is_used_when_compute_memory_is_unavailable():
    library = Library()
    library.nvmlDeviceGetGraphicsRunningProcesses_v3 = (
        library.nvmlDeviceGetComputeRunningProcesses_v3
    )
    library.nvmlDeviceGetComputeRunningProcesses_v3 = lambda *args: 3
    assert nvml.NvmlGpuProbe(library).sample(42)["proc/vram_mb"] == 12.0


class LibraryV2(Library):
    """A driver with the v2 memory call, which leaves reserved memory out of `used`."""

    def nvmlDeviceGetMemoryInfo_v2(self, handle, value):
        assert value._obj.version == nvml._MEMORY_V2
        value._obj.total, value._obj.reserved = 15360 * 1024**2, 447 * 1024**2
        value._obj.used = 0
        return 0

    def nvmlDeviceGetName(self, handle, buffer, length):
        buffer.value = b"Tesla T4"
        return 0


def test_memory_in_use_leaves_out_what_the_driver_reserves():
    assert C.sizeof(nvml._MemoryV2) == 40 and nvml._MEMORY_V2 == 0x02000028
    reading = nvml.NvmlGpuProbe(LibraryV2()).sample()
    assert reading["gpu/vram_used_mb"] == 0.0 and reading["gpu/vram_total_mb"] == 15360.0
    # A driver without the v2 call falls back to v1.
    assert nvml.NvmlGpuProbe(Library()).sample()["gpu/vram_used_mb"] == 100.0


def test_static_info_names_the_selected_card():
    assert nvml.NvmlGpuProbe(LibraryV2()).static_info() == {
        "name": "Tesla T4",
        "vram_total_mb": 15360.0,
    }
    assert "name" not in nvml.NvmlGpuProbe(Library()).static_info()
