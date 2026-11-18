"""Probe routing, persisted peaks, and their public presentation."""

import pytest

import training_tracker as tt
from training_tracker import probes
from training_tracker.launcher.cli import main
from training_tracker.probes.base import Probe
from training_tracker.probes.gpu_adl import SENSORS
from training_tracker.probes.metrics import METRICS
from training_tracker.report.page import build_html
from training_tracker.report.text import build_markdown
from training_tracker.store import RunReader


class FakeProbe(Probe):
    def __init__(self, name, values, active=True):
        self.name, self.values, self.active = name, values, active
        self.closed = False

    def available(self):
        return self.active

    def sample(self, pid=None):
        return self.values

    def close(self):
        self.closed = True


@pytest.mark.parametrize("amd_name", ["gpu_linux_amd", "gpu_adl"])
def test_nvml_owns_vendor_sensors_without_filling_gaps_from_another_card(amd_name):
    amd = FakeProbe(amd_name, {"gpu/temp_c": 70.0, "gpu/power_w": 90.0})
    nvidia = FakeProbe("gpu_nvml", {"gpu/temp_c": 45.0})
    assert probes.sample_once([amd, nvidia]) == {"gpu/temp_c": 45.0}
    nvidia.values = {}
    assert probes.sample_once([amd, nvidia]) == {}
    nvidia.active = False
    assert probes.sample_once([amd]) == amd.values


@pytest.mark.parametrize(
    "platform, names",
    [
        ("win32", ["cpu", "gpu_adl", "gpu_nvml", "gpu_windows"]),
        ("linux", ["cpu", "gpu_linux_amd", "gpu_nvml"]),
    ],
)
def test_default_probes_include_available_platform_candidates(monkeypatch, platform, names):
    monkeypatch.setattr(probes.sys, "platform", platform)
    modules = {
        "cpu": "CpuProbe",
        "gpu_adl": "AdlGpuProbe",
        "gpu_nvml": "NvmlGpuProbe",
        "gpu_windows": "WindowsGpuProbe",
        "gpu_linux": "LinuxAmdGpuProbe",
    }
    for module, cls in modules.items():
        name = "gpu_linux_amd" if module == "gpu_linux" else module
        monkeypatch.setattr(
            f"training_tracker.probes.{module}.{cls}", lambda name=name: FakeProbe(name, {})
        )
    assert [probe.name for probe in probes.default_probes()] == names


def test_default_probes_discard_unavailable_instances(monkeypatch):
    missing = FakeProbe("missing", {}, False)
    monkeypatch.setattr(probes, "probe_candidates", lambda: [missing])
    assert probes.default_probes() == []
    assert missing.closed


def test_doctor_lists_unavailable_probes_and_only_observed_keys(store, monkeypatch, capsys):
    fake = FakeProbe("gpu_adl", {"gpu/temp_c": 42.0})
    missing = FakeProbe("gpu_nvml", {}, False)
    monkeypatch.setattr(probes, "probe_candidates", lambda: [fake, missing])
    monkeypatch.setattr("training_tracker.probes.hardware.system_info", lambda **kwargs: {})
    assert main(["doctor"]) == 0
    output = capsys.readouterr().out
    assert "gpu_adl          active" in output
    assert "gpu_nvml         unavailable" in output
    assert "gpu/temp_c" in output and "°C" in output
    assert "gpu/power_w" not in output
    assert fake.closed and missing.closed


@pytest.fixture
def sensor_run(store, monkeypatch):
    fake = FakeProbe(
        "gpu_adl",
        {
            "gpu/temp_c": 50.0,
            "gpu/temp_hotspot_c": 65.0,
            "gpu/temp_mem_c": 80.0,
            "gpu/power_w": 75.0,
            "gpu/clock_mhz": 1200.0,
        },
    )
    monkeypatch.setattr(probes, "default_probes", lambda: [fake])
    run = tt.init(project="demo", name="sensors", argv=[])
    assert run._sampler is not None
    run._sampler._tick()
    fake.values = {
        "gpu/temp_c": 45.0,
        "gpu/temp_hotspot_c": 70.0,
        "gpu/power_w": 60.0,
        "gpu/clock_mhz": 1100.0,
    }
    run.finish()
    return RunReader(run.dir)


def test_sensor_peaks_persist_and_have_units_in_show_and_both_reports(sensor_run, capsys):
    peaks = sensor_run.status()["peaks"]
    assert peaks == {
        "gpu/temp_c": 50.0,
        "gpu/temp_hotspot_c": 70.0,
        "gpu/temp_mem_c": 80.0,
        "gpu/power_w": 75.0,
    }
    assert main(["show", sensor_run.id]) == 0
    show = capsys.readouterr().out
    html = build_html([sensor_run], "test")
    markdown = build_markdown([sensor_run], "test")
    for output in (show, html, markdown):
        for key in peaks:
            assert key in output
        assert "°C" in output and "W" in output
    assert "gpu/clock_mhz" in html and "MHz" in html
    assert "<td>gpu/power_w</td><td>W</td><td>75</td>" in html
    assert "| gpu/power_w | W | 75 |" in markdown


@pytest.mark.parametrize(("backend", "shown"), [("cpu", False), ("rocm", True)])
def test_a_cpu_run_does_not_list_the_gpu_readings_as_its_peaks(
    store, monkeypatch, capsys, backend, shown
):
    """On a desktop the card is busy drawing the screen while a run trains on the CPU."""
    fake = FakeProbe("gpu_adl", {"gpu/temp_c": 50.0, "proc/rss_mb": 300.0})
    monkeypatch.setattr(probes, "default_probes", lambda: [fake])
    run = tt.init(project="demo", argv=[])
    run.register_backend({"backend": backend, "framework": "torch 2.0", "device_name": "x"})
    run._sampler._tick()
    run.finish()
    reader = RunReader(run.dir)
    recorded = reader.status()["peaks"]
    assert recorded == {"gpu/temp_c": 50.0, "proc/rss_mb": 300.0}, "the record keeps every reading"
    assert main(["show", run.id]) == 0
    show = capsys.readouterr().out
    for output in (show, build_html([reader], "test"), build_markdown([reader], "test")):
        assert "proc/rss_mb" in output
        assert ("gpu/temp_c" in output.split("peaks")[-1]) is shown


def test_unverified_run_labels_gpu_peaks_as_machine_gpu(tmp_path, monkeypatch, capsys):
    import json

    monkeypatch.setenv("TT_HOME", str(tmp_path))
    run = tt.init(project="p", name="unverified", argv=[])
    run.finish()
    status = json.loads((run.dir / "status.json").read_text(encoding="utf-8"))
    status["peaks"] = {"gpu/power_w": 85.0, "proc/rss_mb": 120.0}
    (run.dir / "status.json").write_text(json.dumps(status), encoding="utf-8")

    assert main(["show", run.id]) == 0
    out = capsys.readouterr().out
    assert "the machine's GPU while the run was alive" in out
    assert "gpu/power_w" in out

    assert main(["show", run.id, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    # The label is for people; the JSON keeps the readings as they were recorded.
    assert payload["run"]["peaks"] == {"gpu/power_w": 85.0, "proc/rss_mb": 120.0}


def test_missing_sensor_samples_do_not_invent_or_reset_peaks():
    sampler = probes.Sampler(lambda reading: None)
    probe = FakeProbe("gpu_adl", {"gpu/temp_c": -5.0})
    sampler.probes = [probe]
    sampler.sample()
    probe.values = {}
    sampler.sample()
    assert sampler.peaks == {"gpu/temp_c": -5.0}


def test_every_adl_key_has_label_and_unit():
    assert all(key in METRICS and all(METRICS[key]) for key in SENSORS.values())


def test_dashboard_api_exposes_sensor_units(sensor_run):
    client_module = pytest.importorskip("fastapi.testclient")
    from training_tracker.server.app import create_app

    with client_module.TestClient(create_app(), base_url="http://127.0.0.1") as client:
        system = client.get(f"/api/runs/{sensor_run.id}/system").json()
        detail = client.get(f"/api/runs/{sensor_run.id}").json()
    assert system["metadata"]["gpu/power_w"] == {"label": "GPU power", "unit": "W"}
    assert system["metadata"]["gpu/temp_hotspot_c"]["unit"] == "°C"
    assert detail["system_metadata"] == system["metadata"]


@pytest.mark.parametrize(
    "module, filename", [("gpu_adl", "atiadlxx.dll"), ("gpu_nvml", "nvml.dll")]
)
def test_vendor_loaders_use_the_system_path_and_declare_signatures(
    monkeypatch, tmp_path, module, filename
):
    import importlib

    probe_module = importlib.import_module(f"training_tracker.probes.{module}")

    class Functions:
        def __init__(self):
            self.functions = {}

        def __getattr__(self, name):
            return self.functions.setdefault(name, lambda *args: 0)

    library = Functions()
    loaded = []
    monkeypatch.setattr(probe_module.sys, "platform", "win32")
    monkeypatch.setattr(probe_module, "system_dll", lambda name: str(tmp_path / name))

    def load(path):
        loaded.append(path)
        return library

    monkeypatch.setattr(probe_module.C, "CDLL", load)
    assert probe_module._load_library() is library
    assert loaded == [str(tmp_path / filename)]
    assert all(
        hasattr(fn, "argtypes") and hasattr(fn, "restype") for fn in library.functions.values()
    )


def test_windows_system_directory_is_resolved_by_the_os(monkeypatch, tmp_path):
    from training_tracker.probes import _dll

    def directory(buffer, size):
        buffer.value = str(tmp_path)
        return len(str(tmp_path))

    class Kernel:
        GetSystemDirectoryW = staticmethod(directory)

    def load(name, winmode):
        assert name == "kernel32.dll" and winmode == 0x00000800
        return Kernel()

    monkeypatch.setattr(_dll.ctypes, "WinDLL", load, raising=False)
    assert _dll.system_dll("atiadlxx.dll") == str(tmp_path / "atiadlxx.dll")
