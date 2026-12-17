"""MPS contracts exercised without an accelerator or a Mac."""

import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import warnings
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from kit_support import (
    FAILING_JOB,
    FAKE_CAT,
    FAKE_RM,
    FAKE_TEE,
    INTERRUPTIBLE_JOB,
    REMOTE_CHECK,
    SHELLS,
    check_results_after_ctrl_c,
    press_ctrl_c_during_job,
    write_tool,
)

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


STEP_NAMES = [
    "1_machine_info",
    "2_install_and_version",
    "3_probes_and_nvml",
    "4_smoke_test",
    "5_benchmark_data",
    "6_benchmark_runs",
    "7_epoch_stop",
    "8_read_results",
    "9_export_bundles",
    "10_pack_results",
]


def test_job_ctrl_c_ends_the_step_skips_the_rest_and_still_packs(tmp_path, monkeypatch, capsys):
    job = load_job()
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"quick": True, "work": str(tmp_path / "work")}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["job.py", "--config", str(config)])
    monkeypatch.setattr(job, "_step_machine_info", lambda *a: ("fake machine", False))
    monkeypatch.setattr(job, "_step_install_wheel", lambda *a: ("fake installed", False))

    def ctrl_c(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(job, "_step_probes", ctrl_c)
    later = []
    for name in (
        "_step_smoke",
        "_locate_nuclei_dir",
        "_step_prepare_data",
        "_step_benchmark_runs",
        "_step_stop_epoch",
        "_query_show_json",
        "_step_read_results",
        "_step_export_bundles",
    ):
        monkeypatch.setattr(job, name, lambda *a, name=name: later.append(name))

    try:
        status = job.main()
    except KeyboardInterrupt:
        # Let out, it would stop the whole test session rather than fail this test.
        pytest.fail("the Ctrl+C ended job.main() before it packed anything")
    assert status == 130
    assert later == []
    summary = json.loads((tmp_path / "work/results/summary.json").read_text(encoding="utf-8"))
    assert summary["interrupted"] and not summary["passed"]
    # Every step is listed, so that the summary says how far the job got.
    assert [step["name"] for step in summary["steps"]] == STEP_NAMES
    steps = {step["name"]: step for step in summary["steps"]}
    assert steps["1_machine_info"]["passed"] and steps["2_install_and_version"]["passed"]
    stopped = steps["3_probes_and_nvml"]
    assert stopped["interrupted"] and not stopped["passed"] and "Ctrl+C" in stopped["failure"]
    for name in STEP_NAMES[3:9]:
        assert steps[name]["skipped"] and not steps[name]["passed"], name
        assert not steps[name]["interrupted"] and "interrupted" in steps[name]["detail"], name
    assert steps["10_pack_results"]["passed"]
    with zipfile.ZipFile(tmp_path / "results.zip") as archive:
        assert json.loads(archive.read("summary.json")) == summary
    out = capsys.readouterr().out
    assert "INTERRUPTED 3_probes_and_nvml" in out
    assert out.rstrip().endswith("VERDICT: INTERRUPTED (3/10 steps passed)")


def _hang_up_as_by_default():
    # As in a terminal; a test run under nohup would otherwise pass SIGHUP on ignored.
    signal.signal(signal.SIGHUP, signal.SIG_DFL)


@pytest.mark.skipif(sys.platform == "win32", reason="sends POSIX signals, which Windows lacks")
@pytest.mark.parametrize("signal_name", ["SIGINT", "SIGHUP"], ids=["ctrl-c", "terminal-closed"])
def test_job_packs_after_ctrl_c_when_its_reader_has_gone(tmp_path, signal_name):
    """The Ctrl+C can end the program reading job.py's output, tee in the kits, as well.

    job.py's prints then fail, and that must not stop it packing or change its status.
    Closing the terminal sends SIGHUP instead, which used to end job.py at once: nothing
    was packed, and the epoch-stop run, in a session of its own, went on training.
    """
    config = {"work": str(tmp_path / "work"), "out": str(tmp_path / "results.zip")}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "job.py").write_text(INTERRUPTIBLE_JOB, encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "job.py", "--config", "config.json"],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        preexec_fn=_hang_up_as_by_default,
    )
    try:
        deadline = time.monotonic() + 60
        while not (tmp_path / "job-started").exists():
            assert proc.poll() is None, "job.py ended before its first step"
            assert time.monotonic() < deadline, "job.py never reached its first step"
            time.sleep(0.05)
        proc.stdout.close()
        proc.send_signal(getattr(signal, signal_name))
        status = proc.wait(timeout=60)
        errors = proc.stderr.read().decode("utf-8", errors="replace")
    finally:
        proc.kill()
        proc.wait()
    assert status == 130, errors
    assert "Traceback" not in errors and "BrokenPipeError" not in errors, errors
    with zipfile.ZipFile(tmp_path / "results.zip") as archive:
        summary = json.loads(archive.read("summary.json"))
    assert summary["interrupted"] and summary["steps"][0]["interrupted"]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGHUP")
def test_job_leaves_an_ignored_hang_up_ignored():
    """A job started under nohup goes on when its terminal closes, as nohup means."""
    job = load_job()
    before = signal.getsignal(signal.SIGHUP)
    try:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        with job._hang_up_as_ctrl_c():
            assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
        signal.signal(signal.SIGHUP, signal.SIG_DFL)
        with job._hang_up_as_ctrl_c():
            assert signal.getsignal(signal.SIGHUP) is signal.default_int_handler
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_DFL
    finally:
        signal.signal(signal.SIGHUP, before)


def test_job_ignores_a_second_ctrl_c_while_it_packs(tmp_path, monkeypatch):
    """A second Ctrl+C in the seconds the archive takes would leave no archive at all."""
    job = load_job()
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"quick": True, "work": str(tmp_path / "work")}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["job.py", "--config", str(config)])
    monkeypatch.setattr(job, "_step_machine_info", lambda *a: ("fake machine", False))

    def ctrl_c(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(job, "_step_install_wheel", ctrl_c)
    pack = job._step_pack

    def second_ctrl_c_then_pack(*args):
        signal.raise_signal(signal.SIGINT)
        return pack(*args)

    monkeypatch.setattr(job, "_step_pack", second_ctrl_c_then_pack)
    before = signal.getsignal(signal.SIGINT)
    try:
        status = job.main()
    except KeyboardInterrupt:
        pytest.fail("the second Ctrl+C stopped job.main() while it packed")
    assert status == 130
    with zipfile.ZipFile(tmp_path / "results.zip") as archive:
        assert json.loads(archive.read("summary.json"))["interrupted"]
    # Ctrl+C works again afterwards, for a notebook that ran the job in its own process.
    assert signal.getsignal(signal.SIGINT) == before


def test_stream_command_ends_its_command_after_ctrl_c(monkeypatch):
    """A command that has not stopped by itself soon after a Ctrl+C is ended, not left running."""
    job = load_job()
    monkeypatch.setattr(job, "CHILD_STOP_WAIT_S", 0.2)
    started = []

    class RecordingPopen(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            started.append(self)

    monkeypatch.setattr(job.subprocess, "Popen", RecordingPopen)
    say = job._say

    def ctrl_c_at_the_first_line(text):
        if text == "command running":
            raise KeyboardInterrupt
        say(text)

    monkeypatch.setattr(job, "_say", ctrl_c_at_the_first_line)
    # The Ctrl+C here reaches job.py alone, so the command goes on as if it had missed it.
    command = "import time\nprint('command running', flush=True)\ntime.sleep(60)\n"
    try:
        with pytest.raises(KeyboardInterrupt):
            job._stream_command([sys.executable, "-c", command], env=dict(os.environ))
        assert len(started) == 1 and started[0].poll() is not None
    finally:
        for proc in started:
            proc.kill()
            proc.wait()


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


_FAKE_MAC_PYTHON = """import os, pathlib, shutil, subprocess, sys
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
    # The job.py the test put in the kit, run by a real interpreter.
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
"""

_FAKE_MAC_UV = """import pathlib, shutil
path = pathlib.Path('.venv/bin/python')
path.parent.mkdir(parents=True)
shutil.copyfile('tools/python3', path)
path.chmod(0o755)
"""


def fake_mac_kit(kit: Path, job_source: str, with_uv: bool = False) -> dict[str, str]:
    """The Mac kit's files in `kit`, and an environment whose `PATH` holds stand-ins only."""
    tools = kit / "tools"
    tools.mkdir()
    write_tool(tools, "uname", 'import sys\nprint("Darwin" if sys.argv[1] == "-s" else "arm64")\n')
    write_tool(tools, "python3", _FAKE_MAC_PYTHON)
    if with_uv:
        write_tool(tools, "uv", _FAKE_MAC_UV)
    write_tool(tools, "cat", FAKE_CAT)
    write_tool(tools, "tee", FAKE_TEE)
    write_tool(tools, "rm", FAKE_RM)
    (kit / "reapoch-0.0.0-py3-none-any.whl").write_bytes(b"fake")
    (kit / "examples.zip").write_bytes(b"fake")
    (kit / "job.py").write_text(job_source, encoding="utf-8")
    # A private PATH ensures this cannot reach a real installer or accelerator.
    return {**os.environ, "PATH": str(tools)}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell bootstrap uses sh")
@pytest.mark.parametrize("with_uv", [False, True])
def test_mac_bootstrap_with_fake_tools(tmp_path, with_uv):
    env = fake_mac_kit(tmp_path, FAILING_JOB, with_uv)
    result = subprocess.run(
        ["/bin/sh", str(REMOTE_CHECK / "mac.sh")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=env,
    )
    # job.py's own status: not tee's, and not a 1 that stands in for every failure.
    assert result.returncode == 3, result.stderr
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
@pytest.mark.parametrize("shell", SHELLS)
def test_mac_bootstrap_keeps_results_and_status_after_ctrl_c(tmp_path, shell):
    """A Ctrl+C in the terminal reaches the script, job.py and tee at once.

    job.py packs what it has, and the script and tee wait for it instead of ending first.
    """
    env = fake_mac_kit(tmp_path, INTERRUPTIBLE_JOB)
    status, out, err = press_ctrl_c_during_job(shell, REMOTE_CHECK / "mac.sh", tmp_path, env)
    check_results_after_ctrl_c(tmp_path, status, out, err)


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
