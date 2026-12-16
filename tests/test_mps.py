"""MPS contracts exercised without an accelerator or a Mac."""

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from training_tracker import backends
from training_tracker.backends.mps import MpsBackend
from training_tracker.probes.darwin import DarwinProbe
from training_tracker.probes.hardware_darwin import darwin_info


def fake_torch(monkeypatch, **overrides):
    calls = []
    mps = SimpleNamespace(
        synchronize=lambda: calls.append("sync"),
        current_allocated_memory=lambda: 2 * 1024**2,
        driver_allocated_memory=lambda: 3 * 1024**2,
        recommended_max_memory=lambda: 8 * 1024**2,
    )
    mps.__dict__.update(overrides)
    fake = SimpleNamespace(
        backends=SimpleNamespace(
            mps=SimpleNamespace(is_built=lambda: True, is_available=lambda: True)
        ),
        mps=mps,
        device=lambda name: name,
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    return fake, calls


def fail(*args, **kwargs):
    raise RuntimeError("fake failure")


def test_backend_contract(monkeypatch):
    fake, calls = fake_torch(monkeypatch)
    backend = backends.get("mps")
    assert backend.available()
    assert backend.device(9) == "mps"
    backend.synchronize(None)
    assert calls == ["sync"] and backend.has_sync
    assert backend.autocast_device_type(None) == "mps"
    assert backend.memory_stats(None) == {
        "gpu/torch_allocated_mb": 2,
        "gpu/mps_driver_allocated_mb": 3,
    }
    fake.backends.mps.is_built = lambda: False
    assert not backend.available()
    fake.backends.mps.is_built = fail
    assert not backend.available()
    fake.backends.mps = None
    assert not backend.available()
    assert backends.DEFAULT_ORDER.index("mps") < backends.DEFAULT_ORDER.index("cpu")


def test_description_and_partial_memory(monkeypatch):
    fake, _ = fake_torch(monkeypatch, driver_allocated_memory=fail)
    monkeypatch.setattr(
        "training_tracker.probes.hardware_darwin.darwin_info",
        lambda: {"gpu": "Apple Test integrated GPU", "os_build": "99.1"},
    )
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    description = MpsBackend().describe(None)
    assert description == dict(
        device_name="Apple Test integrated GPU",
        driver="99.1",
        memory_shared=True,
        mps_fallback_env="0",
        mps_recommended_max_memory_mb=8,
    )
    assert "vram_total_mb" not in description
    assert MpsBackend().memory_stats(None) == {"gpu/torch_allocated_mb": 2}
    fake.mps.current_allocated_memory = fail
    fake.mps.recommended_max_memory = fail
    assert MpsBackend().memory_stats(None) is None
    assert "mps_recommended_max_memory_mb" not in MpsBackend().describe(None)


def test_darwin_hardware():
    values = {
        "machdep.cpu.brand_string": b"Apple Test\0",
        "hw.logicalcpu": (8).to_bytes(4, "little"),
        "hw.memsize": (16 * 1024**3).to_bytes(8, "little"),
    }
    assert darwin_info(values.__getitem__, lambda: ("99.1", "", "")) == {
        "cpu": "Apple Test",
        "cpu_threads": 8,
        "ram_gb": 16,
        "gpu": "Apple Test integrated GPU",
        "os_name": "macOS",
        "os_build": "99.1",
        "gpu_driver": "99.1",
    }
    assert darwin_info(fail, fail) == {}


def test_darwin_probe_deltas_and_missing_readings():
    readings = iter([(10, 20), (20, 40), (20, 40)])
    calls = SimpleNamespace(
        cpu=lambda: next(readings), ram=lambda: (1024**2, 4 * 1024**2), rss=lambda pid: 2 * 1024**2
    )
    probe = DarwinProbe(calls)
    assert probe.available()
    assert probe.sample(123) == {
        "cpu/util": 50,
        "ram/used_mb": 1,
        "ram/total_mb": 4,
        "proc/rss_mb": 2,
    }
    assert "cpu/util" not in probe.sample()
    calls.cpu = calls.ram = calls.rss = fail
    assert probe.sample(123) == {}


def test_darwin_registration(monkeypatch):
    import training_tracker.probes as probes

    monkeypatch.setattr(probes.sys, "platform", "darwin")
    monkeypatch.setattr(
        "training_tracker.probes.darwin.DarwinCalls", lambda: SimpleNamespace(cpu=fail)
    )
    candidates = probes.probe_candidates()
    assert len(candidates) == 1 and isinstance(candidates[0], DarwinProbe)


def load_job():
    path = Path(__file__).resolve().parents[1] / "scripts/remote_check/job.py"
    spec = importlib.util.spec_from_file_location("mps_check_job", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_job_without_mps_records_failure_and_skips(tmp_path, monkeypatch):
    job = load_job()
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"backend": "mps", "quick": True, "work": str(tmp_path / "work")}),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["job.py", "--config", str(config)])
    monkeypatch.setattr(job, "_step_machine_info", lambda *a: ("fake machine", False))
    monkeypatch.setattr(job, "_step_install_wheel", lambda *a: ("fake installed", False))
    monkeypatch.setattr(job, "_step_probes", lambda *a: ("fake probes", False))
    seen_env = {}

    def stream(*a, **k):
        seen_env.update(k.get("env") or {})
        return 1, ["MPS unavailable"]

    monkeypatch.delenv("TT_PREFLIGHT", raising=False)
    monkeypatch.setattr(job, "_stream_command", stream)
    monkeypatch.setattr(job, "_query_show_json", lambda *a: None)
    monkeypatch.setattr(job, "_locate_nuclei_dir", fail)
    assert job.main() == 1
    # The check kit lets the pre-flight memory check report without stopping a training.
    assert seen_env["TT_PREFLIGHT"] == "warn"
    summary = json.loads((tmp_path / "work/results/summary.json").read_text())
    steps = {s["name"]: s for s in summary["steps"]}
    assert not steps["4_smoke_test"]["passed"]
    for number in range(5, 9):
        step = next(s for s in summary["steps"] if s["name"].startswith(str(number)))
        assert step["skipped"] and "MPS smoke test failed" in step["detail"]
    assert not steps["9_export_bundles"]["passed"]
    assert (tmp_path / "results.zip").is_file()
    assert (tmp_path / "work/results/smoke.txt").read_text() == "MPS unavailable\n"


def test_macos_never_invokes_nvidia(monkeypatch, tmp_path):
    job = load_job()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(job.shutil, "which", fail)
    monkeypatch.setattr(job, "_run_checked", lambda *a, **k: ["{}"])
    monkeypatch.setattr(job, "_stream_command", lambda *a, **k: (0, ["{}"]))
    job._step_machine_info(tmp_path, {})
    job._step_probes(tmp_path, {})
    payload = json.loads((tmp_path / "nvml_crosscheck.json").read_text())
    assert payload["skipped"] and "macOS" in payload["skip_reason"]


def test_mps_warning_and_seed(monkeypatch):
    torch = pytest.importorskip("torch")
    import training_tracker.torch as helpers
    from training_tracker.sdk.run import seed_everything

    events = []
    run = SimpleNamespace(_finished=False, event=lambda name, **kw: events.append((name, kw)))

    # The watcher uses weak keys, so give it a hashable run object.
    class Run:
        _finished = False

        def event(self, name, **kw):
            events.append((name, kw))

    run = Run()
    monkeypatch.setattr(helpers, "active_run", lambda: run)
    monkeypatch.setattr(warnings, "showwarning", lambda *a: None)
    helpers._watch_cpu_fallback(run)
    text = (
        "The operator 'aten::foo' is not currently supported on the MPS backend and will "
        "fall back to run on the CPU. This may have performance implications."
    )
    warnings.showwarning(text, UserWarning, "fake.py", 1)
    assert events == [("op_cpu_fallback", {"op": "aten::foo"})]
    seeded = []
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "manual_seed", seeded.append)
    assert "torch.mps" in seed_everything(7)
    assert seeded == [7]


def test_scaler_fallback_and_amp_setup_errors(monkeypatch):
    torch = pytest.importorskip("torch")
    from training_tracker.torch import smoke

    monkeypatch.setattr(torch.amp, "GradScaler", fail)
    scaler, reason = smoke._make_scaler("mps")
    assert scaler is None and "fake failure" in reason
    info = SimpleNamespace(device="mps", _backend=SimpleNamespace(autocast_device_type=fail))
    assert smoke.amp_benchmark(info)["supported"] is False


def test_select_mps_records_shared_memory_and_fallback_setting(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    import training_tracker.torch as helpers

    backend = MpsBackend()
    monkeypatch.setattr(helpers._backends, "resolve", lambda *a: (backend, "explicit", None))
    monkeypatch.setattr(backend, "device", lambda index: torch.device("cpu"))
    monkeypatch.setattr(helpers, "system_info", lambda: {"gpu_vram_mb": 999})
    monkeypatch.setattr(helpers, "load_machine_config", lambda: {})
    monkeypatch.setenv("TT_HOME", str(tmp_path))
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    monkeypatch.setattr("training_tracker.probes.hardware_darwin.darwin_info", lambda: {})
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 1024**2)
    info = helpers.select_device(backend="mps", probe=False)
    assert info.to_dict()["mps_fallback_env"] == "1"
    assert info.to_dict()["memory_shared"] is True
    assert info.vram_total_mb is None
    from training_tracker.torch.capabilities import cache_key

    assert cache_key("mps", info.details, "fake") != cache_key("mps", {}, "fake")


def test_capability_fp32_overrides_default_float64(monkeypatch):
    torch = pytest.importorskip("torch")
    from training_tracker.torch.capabilities import _fixture

    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        x, layer, reference = _fixture()
        assert x.dtype == layer.weight.dtype == reference.dtype == torch.float32
    finally:
        torch.set_default_dtype(previous)


def test_mps_rng_capture_restore_and_query_failure(monkeypatch, tmp_path, capsys):
    torch = pytest.importorskip("torch")
    from training_tracker.torch import load_checkpoint, save_checkpoint

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    monkeypatch.setattr(torch.mps, "is_available", lambda: True)
    state = torch.tensor([1, 2], dtype=torch.uint8)
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda: state)
    restored = []
    monkeypatch.setattr(torch.mps, "set_rng_state", restored.append)
    saved = {}

    def save(payload, **kwargs):
        saved.update(payload)
        return tmp_path / "checkpoint.pt"

    run = SimpleNamespace(checkpoints=SimpleNamespace(save=save))
    model = torch.nn.Linear(1, 1)
    save_checkpoint(run, 1, model)
    assert torch.equal(saved["rng_state"]["mps"], state)
    path = tmp_path / "checkpoint.pt"
    torch.save(saved, path)
    load_checkpoint(path, restore_rng=True)
    assert torch.equal(restored[0], state)
    monkeypatch.setattr(torch.mps, "is_available", fail)
    save_checkpoint(run, 2, model)
    assert "mps" not in saved["rng_state"]
    load_checkpoint(path, restore_rng=True)
    output = capsys.readouterr().err
    assert "could not capture mps" in output and "could not restore mps" in output


def test_darwin_native_call_interpretation(monkeypatch):
    import training_tracker.probes.darwin as darwin

    calls = object.__new__(darwin.DarwinCalls)

    def statistics(flavour, size, wide=False, needed=4):
        if flavour == 3:
            return [10, 20, 60, 10]
        assert flavour == 4 and size == 38 and wide
        return [2, 5, 3, 1] + [0] * 34

    monkeypatch.setattr(calls, "statistics", statistics)
    monkeypatch.setattr(
        darwin, "sysctl", lambda name: (100 if name == "hw.memsize" else 4).to_bytes(8, "little")
    )
    assert calls.cpu() == (40, 100)
    assert calls.ram() == (80, 100)

    def pidinfo(pid, flavour, arg, data, size):
        assert (pid, flavour, arg, size) == (123, 4, 0, 96)
        data[1] = 4096
        return size

    calls.lib = SimpleNamespace(proc_pidinfo=pidinfo)
    assert calls.rss(123) == 4096
    calls.lib.proc_pidinfo = lambda *a: 0
    with pytest.raises(OSError):
        calls.rss(123)


def test_darwin_host_statistics_releases_port_on_failure():
    import ctypes

    from training_tracker.probes.darwin import DarwinCalls

    calls = object.__new__(DarwinCalls)
    freed = []
    calls.lib = SimpleNamespace(
        mach_host_self=lambda: 9,
        host_statistics=lambda *a: 1,
        mach_port_deallocate=lambda task, host: freed.append((task, host)),
    )
    # Avoid loading libSystem while testing ownership and failure handling.
    original = ctypes.c_uint

    class UInt:
        def __new__(cls, value=0):
            return original(value)

        @staticmethod
        def in_dll(lib, name):
            return SimpleNamespace(value=7)

    from unittest.mock import patch

    with patch("training_tracker.probes.darwin.ctypes.c_uint", UInt):
        with pytest.raises(OSError):
            calls.statistics(3, 4)
    assert freed == [(7, 9)]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell bootstrap uses sh")
@pytest.mark.parametrize("with_uv", [False, True])
def test_mac_bootstrap_with_fake_tools(tmp_path, monkeypatch, with_uv):
    import os
    import subprocess

    tools = tmp_path / "tools"
    tools.mkdir()

    def executable(name, source):
        path = tools / name
        path.write_text(f"#!{sys.executable}\n" + source, encoding="utf-8")
        path.chmod(0o755)

    executable("uname", 'import sys\nprint("Darwin" if sys.argv[1] == "-s" else "arm64")\n')
    fake_python = """import os, pathlib, shutil, subprocess, sys
kit = pathlib.Path.cwd()
if sys.argv[1] == '-c':
    raise SystemExit(0)
assert pathlib.Path(os.environ['PIP_CACHE_DIR']).parent == kit
if sys.argv[1:3] == ['-m', 'venv']:
    path = kit / '.venv/bin/python'
    path.parent.mkdir(parents=True)
    shutil.copyfile(__file__, path)
    path.chmod(0o755)
elif sys.argv[1:3] == ['-m', 'pip']:
    (kit / 'installed.txt').write_text(' '.join(sys.argv[3:]), encoding='utf-8')
elif sys.argv[1] == '-':
    result = subprocess.run([sys.executable, '-'], input=sys.stdin.read(), text=True)
    raise SystemExit(result.returncode)
elif sys.argv[1] == 'job.py':
    (kit / 'results.zip').write_bytes(b'fake archive')
    print('fake job failure recorded')
    raise SystemExit(1)
"""
    executable("python3", fake_python)
    if with_uv:
        executable(
            "uv",
            """import pathlib, shutil
path = pathlib.Path('.venv/bin/python')
path.parent.mkdir(parents=True)
shutil.copyfile('tools/python3', path)
path.chmod(0o755)
""",
        )
    # A private PATH ensures this cannot reach a real installer or accelerator.
    executable("cat", "import pathlib, sys\nprint(pathlib.Path(sys.argv[1]).read_text())\n")
    executable(
        "tee",
        "import pathlib, sys\ndata = sys.stdin.read()\n"
        "pathlib.Path(sys.argv[1]).write_text(data)\nsys.stdout.write(data)\n",
    )
    executable(
        "rm",
        "import pathlib, sys\n[pathlib.Path(p).unlink(missing_ok=True) for p in sys.argv[2:]]\n",
    )
    monkeypatch.setenv("PATH", str(tools))
    (tmp_path / "reapoch-0.0.0-py3-none-any.whl").write_bytes(b"fake")
    (tmp_path / "examples.zip").write_bytes(b"fake")
    (tmp_path / "job.py").write_text("# fake", encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts/remote_check/mac.sh"
    result = subprocess.run(
        ["/bin/sh", str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=os.environ.copy(),
    )
    assert result.returncode == 1, result.stderr
    assert "fake job failure recorded" in result.stdout
    assert "Done. Results:" in result.stdout
    assert "fake job failure recorded" in (tmp_path / "job.log").read_text()
    assert not (tmp_path / ".job-status").exists()
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["backend"] == "mps" and config["quick"]
    assert Path(config["work"]).parent == tmp_path
    installed = (tmp_path / "installed.txt").read_text()
    assert installed.startswith("install") and "torch torchvision" in installed


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell bootstrap uses sh")
def test_mac_bootstrap_rejects_other_platforms(tmp_path):
    import subprocess

    script = Path(__file__).resolve().parents[1] / "scripts/remote_check/mac.sh"
    tools = tmp_path / "tools"
    tools.mkdir()
    uname = tools / "uname"
    uname.write_text("#!/bin/sh\necho Other\n", encoding="utf-8")
    uname.chmod(0o755)
    result = subprocess.run(
        ["/bin/sh", str(script)],
        cwd=tmp_path,
        env={"PATH": str(tools)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and "macOS" in result.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tools"]
    # A Mac with an Intel processor, or a terminal under Rosetta.
    uname.write_text('#!/bin/sh\n[ "$1" = -s ] && echo Darwin || echo x86_64\n', encoding="utf-8")
    result = subprocess.run(
        ["/bin/sh", str(script)],
        cwd=tmp_path,
        env={"PATH": str(tools)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and "Apple Silicon Mac" in result.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tools"]


@pytest.mark.parametrize("scaler_enabled", [False, True])
def test_amp_records_scaler_choice_without_mps_hardware(monkeypatch, scaler_enabled):
    pytest.importorskip("torch")
    from contextlib import nullcontext

    from training_tracker.torch import smoke

    class Tensor:
        def to(self, device):
            return self

        def backward(self):
            pass

        def parameters(self):
            return []

        def __call__(self, *args):
            return self

    tensor = Tensor()
    scaler = SimpleNamespace(
        is_enabled=lambda: scaler_enabled,
        scale=lambda loss: loss,
        step=lambda optimizer: None,
        update=lambda: None,
    )

    def layer(*a, **kw):
        return tensor

    fake = SimpleNamespace(
        float16="half",
        manual_seed=lambda seed: None,
        Generator=lambda: SimpleNamespace(manual_seed=lambda seed: None),
        randn=layer,
        randint=layer,
        autocast=lambda *a, **kw: nullcontext(),
        nn=SimpleNamespace(
            Sequential=layer,
            Conv2d=layer,
            ReLU=layer,
            AdaptiveAvgPool2d=layer,
            Flatten=layer,
            Linear=layer,
            functional=SimpleNamespace(cross_entropy=layer),
        ),
        optim=SimpleNamespace(
            SGD=lambda *a, **kw: SimpleNamespace(zero_grad=lambda: None, step=lambda: None)
        ),
        amp=SimpleNamespace(GradScaler=lambda name: scaler),
    )
    monkeypatch.setattr(smoke, "torch", fake)
    info = SimpleNamespace(
        device="fake-mps",
        synchronize=lambda: None,
        _backend=SimpleNamespace(autocast_device_type=lambda device: "mps"),
    )
    result = smoke.amp_benchmark(info, steps=1, warmup=0)
    assert result["supported"] is True
    assert result["grad_scaler"] is scaler_enabled
    assert (result["grad_scaler_reason"] is None) is scaler_enabled


def test_smoke_tries_a_scaler_on_any_float16_device(monkeypatch):
    pytest.importorskip("torch")
    from contextlib import nullcontext

    from training_tracker.torch import smoke

    class Tensor:
        def to(self, device):
            return self

        def backward(self):
            pass

        def parameters(self):
            return []

        def __call__(self, *args):
            return self

    tensor, asked = Tensor(), []

    def layer(*a, **kw):
        return tensor

    def make_scaler(name):
        asked.append(name)
        return SimpleNamespace(
            is_enabled=lambda: True,
            scale=lambda loss: loss,
            step=lambda optimizer: None,
            update=lambda: None,
        )

    names = ("Sequential", "Conv2d", "ReLU", "AdaptiveAvgPool2d", "Flatten", "Linear")
    fake = SimpleNamespace(
        float16="half",
        manual_seed=lambda seed: None,
        Generator=lambda: SimpleNamespace(manual_seed=lambda seed: None),
        randn=layer,
        randint=layer,
        autocast=lambda *a, **kw: nullcontext(),
        nn=SimpleNamespace(
            functional=SimpleNamespace(cross_entropy=layer), **dict.fromkeys(names, layer)
        ),
        optim=SimpleNamespace(
            SGD=lambda *a, **kw: SimpleNamespace(zero_grad=lambda: None, step=lambda: None)
        ),
        amp=SimpleNamespace(GradScaler=make_scaler),
    )
    monkeypatch.setattr(smoke, "torch", fake)
    info = SimpleNamespace(
        device="fake-device",
        synchronize=lambda: None,
        _backend=SimpleNamespace(autocast_device_type=lambda device: "privateuseone"),
    )
    result = smoke.amp_benchmark(info, steps=1, warmup=0)
    # Timed as the Trainer would train: it uses float16 here only with a scaler.
    assert asked == ["privateuseone"] and result["grad_scaler"] is True
