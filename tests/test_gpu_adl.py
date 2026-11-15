"""ADL tests use an injected library and never need a driver."""

import ctypes as C

from training_tracker.probes import gpu_adl as adl


class Library:
    def __init__(self, entries=None, readings=None):
        self.entries = entries or [(0, 1, b"AMD test")]
        self.readings = {0: {8: 45, 14: 0}} if readings is None else readings
        self.closed = 0

    def ADL2_Main_Control_Create(self, allocate, flags, context):
        context._obj.value = 1
        return 0

    def ADL2_Main_Control_Destroy(self, context):
        self.closed += 1
        return 0

    def ADL2_Adapter_NumberOfAdapters_Get(self, context, count):
        count._obj.value = len(self.entries)
        return 0

    def ADL2_Adapter_AdapterInfo_Get(self, context, adapters, size):
        for target, (index, bus, name) in zip(adapters, self.entries, strict=True):
            target.index, target.bus, target.name = index, bus, name
        return 0

    def ADL2_New_QueryPMLogData_Get(self, context, index, output):
        if index not in self.readings:
            return -1
        for sensor, value in self.readings[index].items():
            output._obj.sensors[sensor].supported = 1
            output._obj.sensors[sensor].value = value
        return 0


def test_only_supported_values_including_zero_are_reported():
    probe = adl.AdlGpuProbe(Library())
    assert probe.available()
    assert probe.sample() == {"gpu/temp_c": 45.0, "gpu/fan_rpm": 0.0}
    assert probe.adapter_index == 0
    assert probe.selection_rule == "first_answering"


def test_every_named_sensor_has_a_direct_value():
    values = {
        1: 1500,
        2: 875,
        8: 60,
        9: 65,
        10: 55,
        11: 56,
        14: 1200,
        15: 30,
        16: 775,
        21: 1000,
        22: 850,
        23: 125,
        24: 57,
        25: 58,
        26: 59,
        27: 75,
    }
    probe = adl.AdlGpuProbe(Library(readings={0: values}))
    assert probe.sample() == {
        "gpu/clock_mhz": 1500.0,
        "gpu/mem_clock_mhz": 875.0,
        "gpu/temp_c": 60.0,
        "gpu/temp_mem_c": 65.0,
        "gpu/temp_vrvddc_c": 55.0,
        "gpu/temp_vrmvdd_c": 56.0,
        "gpu/fan_rpm": 1200.0,
        "gpu/fan_pct": 30.0,
        "gpu/soc_voltage_mv": 775.0,
        "gpu/gfx_voltage_mv": 1000.0,
        "gpu/mem_voltage_mv": 850.0,
        "gpu/power_w": 125.0,
        "gpu/temp_vrsoc_c": 57.0,
        "gpu/temp_vrmvdd0_c": 58.0,
        "gpu/temp_vrmvdd1_c": 59.0,
        "gpu/temp_hotspot_c": 75.0,
    }
    assert C.sizeof(adl._PMLog) == 2052
    assert C.sizeof(adl._Adapter) == 1572


def test_first_answering_entry_uses_its_actual_index():
    probe = adl.AdlGpuProbe(Library([(3, 1, b"AMD"), (7, 1, b"AMD")], {7: {8: 50}}))
    assert probe.adapter_index == 7
    assert not probe.ambiguous


def test_multiple_cards_prefer_the_hardware_name(monkeypatch):
    monkeypatch.setattr(
        "training_tracker.probes.gpu_windows.gpu_static_info", lambda: {"name": "AMD second"}
    )
    probe = adl.AdlGpuProbe(
        Library([(0, 1, b"AMD first"), (1, 2, b"AMD second")], {0: {8: 40}, 1: {8: 60}})
    )
    assert probe.adapter_index == 1
    assert probe.ambiguous
    assert probe.selection_rule == "hardware_name_ambiguous"


def test_failed_query_does_not_reuse_old_values():
    library = Library()
    probe = adl.AdlGpuProbe(library)
    library.readings = {}
    assert probe.sample() == {}
    probe.close()
    probe.close()
    assert library.closed == 1
    assert not probe.available()


def test_missing_driver_is_checked_only_once(monkeypatch):
    calls = []

    def missing():
        calls.append(1)
        raise OSError("no driver")

    monkeypatch.setattr(adl.sys, "platform", "win32")
    monkeypatch.setattr(adl, "_load_library", missing)
    probe = adl.AdlGpuProbe()
    for _ in range(3):
        assert not probe.available()
        assert probe.sample() == {}
    assert len(calls) == 1


def test_no_supported_sensors_releases_context():
    library = Library(readings={0: {}})
    assert not adl.AdlGpuProbe(library).available()
    assert library.closed == 1


def test_windows_counters_win_shared_keys(monkeypatch):
    from training_tracker import probes
    from training_tracker.probes.base import Probe

    class Fake(Probe):
        def available(self):
            return True

        def sample(self, pid=None):
            return {"gpu/util": 3.0}

    class Counter(Fake):
        def sample(self, pid=None):
            return {"gpu/util": 7.0}

    monkeypatch.setattr(probes.sys, "platform", "win32")
    monkeypatch.setattr("training_tracker.probes.cpu.CpuProbe", Fake)
    monkeypatch.setattr(adl, "AdlGpuProbe", Fake)
    monkeypatch.setattr("training_tracker.probes.gpu_nvml.NvmlGpuProbe", Fake)
    monkeypatch.setattr("training_tracker.probes.gpu_windows.WindowsGpuProbe", Counter)
    assert probes.sample_once(probes.default_probes())["gpu/util"] == 7.0


def test_a_temperature_sensor_that_reports_zero_is_left_out():
    # Seen on a real card: two regulator sensors marked supported, both reading 0.
    probe = adl.AdlGpuProbe(Library(readings={0: {8: 45, 25: 0, 26: 0, 14: 0}}))
    reading = probe.sample()
    assert reading["gpu/temp_c"] == 45.0
    assert "gpu/temp_vrmvdd0_c" not in reading and "gpu/temp_vrmvdd1_c" not in reading
    assert reading["gpu/fan_rpm"] == 0.0, "a stopped fan is a real reading"
