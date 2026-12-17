"""XPU contracts against fakes; no Intel hardware or driver is used."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
from envs_support import commands, host_platform, make_machine, make_request, tools_for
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
from training_tracker.backends.xpu import XpuBackend
from training_tracker.envs import Tool, plan, validate_request
from training_tracker.envs.presets import find, hardware_warning


@pytest.fixture(autouse=True)
def isolated_xpu(monkeypatch, tmp_path):
    monkeypatch.setenv("TT_HOME", str(tmp_path / "store"))
    monkeypatch.delenv("PYTORCH_ENABLE_XPU_FALLBACK", raising=False)
    monkeypatch.delenv("PYTORCH_DEBUG_XPU_FALLBACK", raising=False)


def fail(*args, **kwargs):
    raise RuntimeError("fake query failed")


def fake_xpu():
    calls = []

    def query(name, result):
        def call(*args):
            calls.append((name, args))
            return result

        return call

    def forbidden(*args, **kwargs):
        calls.append(("forbidden telemetry", args))
        raise AssertionError("telemetry must never be queried")

    xpu = SimpleNamespace(
        _is_compiled=lambda: False,
        _is_in_bad_fork=lambda: False,
        manual_seed_all=lambda seed: None,
        is_available=query("is_available", True),
        synchronize=query("synchronize", None),
        memory_allocated=query("memory_allocated", 2 * 1024**2),
        max_memory_allocated=query("max_memory_allocated", 3 * 1024**2),
        memory_reserved=query("memory_reserved", 4 * 1024**2),
        mem_get_info=query("mem_get_info", (5 * 1024**2, 8 * 1024**2)),
        get_device_name=query("get_device_name", "Intel Test GPU"),
        get_device_properties=query(
            "get_device_properties",
            SimpleNamespace(
                driver_version="test-driver", total_memory=8 * 1024**2, has_fp64=True, has_fp16=True
            ),
        ),
        power_draw=forbidden,
        temperature=forbidden,
        utilization=forbidden,
    )
    return xpu, calls


def install_fake(monkeypatch):
    xpu, calls = fake_xpu()
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(xpu=xpu, device=lambda name, index: (name, index))
    )
    return xpu, calls


def test_backend_contract_and_exact_calls(monkeypatch):
    _, calls = install_fake(monkeypatch)
    backend = backends.get("xpu")
    assert isinstance(backend, XpuBackend)
    assert backend.available() and backend.has_sync
    device = backend.device(2)
    assert device == ("xpu", 2)
    backend.synchronize(device)
    assert backend.autocast_device_type(device) == "xpu"
    assert backend.memory_stats(device) == {
        "gpu/torch_allocated_mb": 2,
        "gpu/torch_peak_mb": 3,
        "gpu/torch_reserved_mb": 4,
        "gpu/vram_used_mb": 3,
        "gpu/vram_total_mb": 8,
    }
    assert backend.describe(device) == {
        "device_name": "Intel Test GPU",
        "driver": "test-driver",
        "vram_total_mb": 8,
        "has_fp64": True,
        "has_fp16": True,
    }
    assert calls == [
        ("is_available", ()),
        ("synchronize", (device,)),
        ("memory_allocated", (device,)),
        ("max_memory_allocated", (device,)),
        ("memory_reserved", (device,)),
        ("mem_get_info", (device,)),
        ("get_device_name", (device,)),
        ("get_device_properties", (device,)),
    ]
    order = backends.DEFAULT_ORDER
    assert order.index("cuda") < order.index("xpu") < order.index("directml")


@pytest.mark.parametrize(
    "properties",
    [
        None,
        {},
        SimpleNamespace(),
        {"has_fp64": False, "has_fp16": True, "total_memory": 1024**2},
        SimpleNamespace(has_fp64=False, has_fp16=True, total_memory=1024**2),
    ],
)
def test_properties_are_optional_attributes_or_mapping(monkeypatch, properties):
    xpu, _ = install_fake(monkeypatch)
    xpu.get_device_properties = lambda device: properties
    description = XpuBackend().describe("xpu:0")
    assert description == (
        {"device_name": "Intel Test GPU", "has_fp64": False, "has_fp16": True, "vram_total_mb": 1}
        if properties and (isinstance(properties, dict) or hasattr(properties, "has_fp64"))
        else {"device_name": "Intel Test GPU"}
    )


@pytest.mark.parametrize("missing", [False, True])
def test_all_xpu_queries_can_fail_or_be_missing(monkeypatch, missing):
    xpu, _ = install_fake(monkeypatch)
    for name in list(vars(xpu)):
        if missing:
            delattr(xpu, name)
        else:
            setattr(xpu, name, fail)
    backend = XpuBackend()
    assert not backend.available()
    backend.synchronize("xpu:0")
    assert backend.memory_stats("xpu:0") is None
    assert backend.describe("xpu:0") == {}
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    assert not backend.available()
    assert backend.memory_stats(None) is None and backend.describe(None) == {}


def test_failed_memory_query_is_absent_not_zero(monkeypatch):
    xpu, _ = install_fake(monkeypatch)
    xpu.mem_get_info = fail
    xpu.max_memory_allocated = fail
    assert XpuBackend().memory_stats("xpu:0") == {
        "gpu/torch_allocated_mb": 2,
        "gpu/torch_reserved_mb": 4,
    }


@pytest.mark.parametrize("value", ["", "0", "1"])
def test_fallback_environment_is_recorded_only_when_set(monkeypatch, value):
    install_fake(monkeypatch)
    backend = XpuBackend()
    assert "xpu_fallback_env" not in backend.describe(None)
    assert "xpu_debug_fallback_env" not in backend.describe(None)
    monkeypatch.setenv("PYTORCH_ENABLE_XPU_FALLBACK", value)
    monkeypatch.setenv("PYTORCH_DEBUG_XPU_FALLBACK", value)
    description = backend.describe(None)
    assert description["xpu_fallback_env"] == description["xpu_debug_fallback_env"] == value


@pytest.mark.parametrize("spelling", ["happends", "happens", "HAPPENS"])
def test_fallback_warning_recorded_once(monkeypatch, spelling):
    pytest.importorskip("torch")
    import training_tracker.torch as helpers

    events = []

    class Run:
        _finished = False

        def event(self, name, **fields):
            events.append((name, fields))

    run = Run()
    monkeypatch.setattr(helpers, "active_run", lambda: run)
    monkeypatch.setattr(warnings, "showwarning", lambda *a: None)
    helpers._watch_cpu_fallback(run)
    text = f"Aten Op fallback from XPU to CPU {spelling}. This may have performance implications."
    if spelling.isupper():
        text = text.upper()
    for _ in range(2):
        warnings.showwarning(text, UserWarning, "fake.py", 1)
    assert events == [("op_cpu_fallback", {"op": "unknown"})]


@pytest.mark.parametrize(
    "platform,python_path",
    [("linux", "/envs/test/bin/python"), ("win32", "D:\\envs\\test\\Scripts\\python.exe")],
)
def test_preset_install_arguments_and_python_versions(platform, python_path):
    location = "/envs/test" if platform == "linux" else "D:\\envs\\test"
    request = make_request("venv", "xpu", platform, location=location)
    assert commands(plan(request, tools_for(platform)))[-1] == [
        python_path,
        "-P",
        "-m",
        "pip",
        "install",
        "--index-url",
        "https://download.pytorch.org/whl/xpu",
        "torch",
        "torchvision",
        "torchaudio",
    ]
    for version in ("3.11", "3.12", "3.13", "3.14", "3.15"):
        assert find("xpu", platform, version)[1] is None
    for version in ("3.10", "3.16"):
        assert find("xpu", platform, version) == (None, "needs Python 3.11 to 3.15")
    assert find("xpu", "darwin")[0] is None


@pytest.mark.parametrize("gpu", ["Intel Test GPU", "0x8086:0x0001", "8086:0001", None])
def test_intel_vendor_does_not_warn(gpu):
    assert hardware_warning("xpu", gpu) is None


@pytest.mark.parametrize("gpu", ["", "AMD Test GPU", "NVIDIA Test GPU"])
def test_other_hardware_warns_without_refusing(gpu):
    warning = hardware_warning("xpu", gpu)
    assert "an Intel GPU" in warning and "build will install but not use one" in warning


def test_linux_intel_pci_vendor_without_database(tmp_path, monkeypatch):
    from training_tracker.probes import hardware

    device = tmp_path / "sys/class/drm/card0/device"
    device.mkdir(parents=True)
    (device / "vendor").write_text("0x8086\n", encoding="utf-8")
    (device / "device").write_text("0x0001\n", encoding="utf-8")
    monkeypatch.setattr(hardware.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(hardware.platform, "release", lambda: "test-kernel")
    monkeypatch.setattr(hardware, "linux_limits", lambda *a: {})
    info = hardware._linux_info(tmp_path / "sys", (), fail, tmp_path / "proc", tmp_path / "cg")
    assert info["gpu"] == "Intel GPU (0x8086:0x0001)"
    assert info["gpu_pci_id"] == "0x8086:0x0001"
    assert info["gpu_vram_mb"] is None
    assert hardware_warning("xpu", info["gpu"]) is None


def test_select_xpu_registers_description_without_hardware(monkeypatch):
    torch = pytest.importorskip("torch")
    import training_tracker.torch as helpers

    xpu, calls = fake_xpu()
    monkeypatch.setattr(torch, "xpu", xpu)
    monkeypatch.setattr(helpers, "system_info", lambda: {})
    monkeypatch.setattr(helpers, "load_machine_config", lambda: {})
    monkeypatch.setenv("PYTORCH_ENABLE_XPU_FALLBACK", "1")
    recorded = []

    class Run:
        config = {}

        def register_backend(self, descriptor, **hooks):
            recorded.append((descriptor, hooks))

    monkeypatch.setattr(warnings, "showwarning", lambda *a: None)
    info = helpers.select_device(Run(), backend="xpu", strict=True, index=2, probe=False)
    assert str(info.device) == "xpu:2" and info.name == "xpu"
    descriptor, hooks = recorded[0]
    assert descriptor["xpu_fallback_env"] == "1" and descriptor["has_fp64"] is True
    hooks["sync"]()
    assert calls[-1] == ("synchronize", (torch.device("xpu:2"),))
    assert all(name != "forbidden telemetry" for name, args in calls)


@pytest.mark.parametrize("device_type", ["cpu", "xpu"])
def test_rng_capture_only_for_xpu_model_and_restore(monkeypatch, tmp_path, device_type):
    torch = pytest.importorskip("torch")
    import training_tracker.torch as helpers

    state = torch.tensor([1, 2], dtype=torch.uint8)
    calls = []
    xpu = SimpleNamespace(
        is_available=lambda: calls.append(("available",)) or True,
        device_count=lambda: calls.append(("count",)) or 2,
        get_rng_state=lambda index: calls.append(("get", index)) or state,
        set_rng_state=lambda value, index: calls.append(("set", index, value)),
    )
    monkeypatch.setattr(torch, "xpu", xpu)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.mps, "is_available", lambda: False)
    model = SimpleNamespace(
        state_dict=lambda: {},
        parameters=lambda: iter([SimpleNamespace(device=SimpleNamespace(type=device_type))]),
        buffers=lambda: iter([]),
    )
    saved = {}

    def save(payload, **kwargs):
        saved.update(payload)
        return tmp_path / "checkpoint.pt"

    run = SimpleNamespace(checkpoints=SimpleNamespace(save=save))
    helpers.save_checkpoint(run, 1, model)
    if device_type == "cpu":
        assert "xpu" not in saved["rng_state"] and calls == []
        return
    assert calls == [("available",), ("count",), ("get", 0), ("get", 1)]
    assert all(torch.equal(value, state) for value in saved["rng_state"]["xpu"])
    path = tmp_path / "checkpoint.pt"
    torch.save(saved, path)
    calls.clear()
    helpers.load_checkpoint(path, restore_rng=True)
    assert calls[:2] == [("available",), ("count",)]
    assert [(kind, index) for kind, index, value in calls[2:]] == [("set", 0), ("set", 1)]
    assert all(torch.equal(value, state) for kind, index, value in calls[2:])
    xpu.get_rng_state = fail
    helpers.save_checkpoint(run, 2, model)
    assert "xpu" not in saved["rng_state"]
    xpu.set_rng_state = fail
    helpers.load_checkpoint(path, restore_rng=True)


def _load_remote_check_job():
    path = Path(__file__).resolve().parents[1] / "scripts/remote_check/job.py"
    spec = importlib.util.spec_from_file_location("xpu_check_job", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


VGA = "VGA compatible controller [0300]"
DISPLAY = "Display controller [0380]"


def _lspci_line(name: str, kind: str = VGA) -> str:
    """A line of `lspci -nn -d 8086:` for an Intel device, with made-up numbers."""
    return f"03:00.0 {kind}: Intel Corporation {name} [8086:ffff] (rev 01)"


def _fake_lspci(lines: list[str]) -> str:
    """A stand-in for lspci that prints `lines` after a device that is no display controller."""
    usb = _lspci_line("USB 3.2 xHCI Host Controller", "USB controller [0c03]")
    text = "".join(line + "\n" for line in [usb, *lines])
    return f"import sys\nsys.stdout.write({text!r})\n"


_FAKE_INTEL_PYTHON = """import os, pathlib, shutil, subprocess, sys
kit = pathlib.Path.cwd()
if sys.argv[1] == '-c':
    raise SystemExit(0)
assert pathlib.Path(os.environ['PIP_CACHE_DIR']).parent == kit
assert pathlib.Path(os.environ['TT_HOME']).parent == kit
assert pathlib.Path(os.environ['TT_CONFIG_DIR']).parent == kit
if sys.argv[1:3] == ['-m', 'venv']:
    path = pathlib.Path(sys.argv[3]) / 'bin/python'
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, path)
    path.chmod(0o755)
elif sys.argv[1:3] == ['-m', 'pip']:
    with (kit / 'pip_calls.txt').open('a', encoding='utf-8') as handle:
        handle.write(' '.join(sys.argv[3:]) + '\\n')
elif sys.argv[1] == '-':
    result = subprocess.run([sys.executable, '-'], input=sys.stdin.read(), text=True)
    raise SystemExit(result.returncode)
elif sys.argv[1] == 'job.py':
    # The job.py the test put in the kit, run by a real interpreter.
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
"""

_FAKE_INTEL_TT = """import os, pathlib, shutil, sys
kit = pathlib.Path.cwd()
assert pathlib.Path(os.environ['TT_HOME']).parent == kit
assert pathlib.Path(os.environ['TT_CONFIG_DIR']).parent == kit
with (kit / 'tt_calls.txt').open('a', encoding='utf-8') as handle:
    handle.write(' '.join(sys.argv[1:]) + '\\n')
(kit / 'tt_project_dir.txt').write_text(repr(os.environ.get('TT_PROJECT_DIR')), encoding='utf-8')
if sys.argv[1:3] == ['env', 'create']:
    target = pathlib.Path(sys.argv[sys.argv.index('--path') + 1])
    path = target / 'bin/python'
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(kit / 'tools/python3', path)
    path.chmod(0o755)
"""

_FAKE_INTEL_UV = """import pathlib, shutil, sys
kit = pathlib.Path.cwd()
if sys.argv[1] == 'venv':
    path = pathlib.Path(sys.argv[-1]) / 'bin/python'
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(kit / 'tools/python3', path)
    path.chmod(0o755)
elif sys.argv[1:3] == ['pip', 'install']:
    with (kit / 'uv_pip_calls.txt').open('a', encoding='utf-8') as handle:
        handle.write(' '.join(sys.argv[3:]) + '\\n')
"""


def fake_intel_kit(
    kit: Path, job_source: str, *, with_uv: bool = False, with_level_zero: bool = True
) -> dict[str, str]:
    """The Intel kit's files in `kit` on a stand-in Arc GPU, and a `PATH` of stand-ins only."""
    tools = kit / "tools"
    tools.mkdir()
    write_tool(tools, "uname", 'import sys\nprint("Linux" if sys.argv[1] == "-s" else "x86_64")\n')
    write_tool(tools, "python3", _FAKE_INTEL_PYTHON)
    write_tool(tools, "tt", _FAKE_INTEL_TT)
    if with_uv:
        write_tool(tools, "uv", _FAKE_INTEL_UV)
    write_tool(tools, "lspci", _fake_lspci([_lspci_line("DG2 [Arc A770]")]))
    write_tool(tools, "cat", FAKE_CAT)
    write_tool(tools, "tee", FAKE_TEE)
    write_tool(tools, "rm", FAKE_RM)

    sysfs = kit / "sys"
    _write_text(sysfs / "class/drm/card0/device/vendor", "0x8086\n")
    _write_text(sysfs / "class/drm/card0/device/class", "0x030000\n")
    lib_dir = kit / "lib"
    lib_dir.mkdir()
    if with_level_zero:
        (lib_dir / "libze_loader.so.1").write_bytes(b"")
        (lib_dir / "libze_intel_gpu.so.1").write_bytes(b"")

    (kit / "reapoch-0.0.0-py3-none-any.whl").write_bytes(b"fake")
    (kit / "examples.zip").write_bytes(b"fake")
    (kit / "job.py").write_text(job_source, encoding="utf-8")
    # A private PATH ensures this cannot reach a real installer, driver or accelerator.
    return {
        **os.environ,
        "PATH": str(tools),
        "REAPOCH_SYSFS_ROOT": str(sysfs),
        "REAPOCH_LIB_DIRS": str(lib_dir),
    }


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell bootstrap uses sh")
@pytest.mark.parametrize("with_uv", [False, True])
@pytest.mark.parametrize("with_level_zero", [False, True])
def test_intel_bootstrap_with_fake_tools(tmp_path, with_uv, with_level_zero):
    env = fake_intel_kit(tmp_path, FAILING_JOB, with_uv=with_uv, with_level_zero=with_level_zero)
    result = subprocess.run(
        ["/bin/sh", str(REMOTE_CHECK / "intel.sh")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=env,
    )
    # job.py's own status: not tee's, and not a 1 that stands in for every failure.
    assert result.returncode == 3, result.stderr
    assert "fake job failure recorded" in result.stdout
    assert "Done. Results:" in result.stdout
    assert "fake job failure recorded" in (tmp_path / "job.log").read_text(encoding="utf-8")
    assert not (tmp_path / ".job-status").exists()

    if with_level_zero:
        assert "libze-intel-gpu1" not in result.stderr
    else:
        assert "libze-intel-gpu1" in result.stderr
        assert "libze1" in result.stderr
        assert "intel-opencl-icd" in result.stderr

    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert config["backend"] == "xpu" and config["quick"] is True
    assert Path(config["work"]).parent == tmp_path

    tt_calls = (tmp_path / "tt_calls.txt").read_text(encoding="utf-8")
    expected_tool = "uv" if with_uv else "venv"
    assert f"--tool {expected_tool}" in tt_calls
    assert "--torch xpu" in tt_calls
    assert str(tmp_path / ".venv") in tt_calls
    # The tests run with TT_PROJECT_DIR empty. The script removes it rather than keep it
    # empty, as intel.ps1 does: to tt the two differ, and Windows PowerShell 5.1 cannot
    # set a variable empty.
    assert (tmp_path / "tt_project_dir.txt").read_text(encoding="utf-8") == "None"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell bootstrap uses sh")
@pytest.mark.parametrize("shell", SHELLS)
def test_intel_bootstrap_keeps_results_and_status_after_ctrl_c(tmp_path, shell):
    """As with the Mac kit: job.py packs what it has, and the script and tee wait for it."""
    env = fake_intel_kit(tmp_path, INTERRUPTIBLE_JOB)
    status, out, err = press_ctrl_c_during_job(shell, REMOTE_CHECK / "intel.sh", tmp_path, env)
    check_results_after_ctrl_c(tmp_path, status, out, err)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell bootstrap uses sh")
def test_intel_bootstrap_rejects_wrong_platform_and_missing_gpu(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/remote_check/intel.sh"
    tools = tmp_path / "tools"
    tools.mkdir()
    uname = tools / "uname"
    uname.write_text("#!/bin/sh\necho Darwin\n", encoding="utf-8")
    uname.chmod(0o755)
    result = subprocess.run(
        ["/bin/sh", str(script)],
        cwd=tmp_path,
        env={"PATH": str(tools)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and "Linux" in result.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tools"]

    uname.write_text('#!/bin/sh\n[ "$1" = -s ] && echo Linux || echo aarch64\n', encoding="utf-8")
    result = subprocess.run(
        ["/bin/sh", str(script)],
        cwd=tmp_path,
        env={"PATH": str(tools)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and "x86_64" in result.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tools"]

    uname.write_text('#!/bin/sh\n[ "$1" = -s ] && echo Linux || echo x86_64\n', encoding="utf-8")
    sysfs = tmp_path / "sys"
    sysfs.mkdir()
    for vendor, pci_class in [
        (None, None),
        ("0x10de\n", "0x030000\n"),
        ("0x8086\n", "0x060000\n"),
    ]:
        if vendor is not None:
            _write_text(sysfs / "class/drm/card0/device/vendor", vendor)
            _write_text(sysfs / "class/drm/card0/device/class", pci_class)
        result = subprocess.run(
            ["/bin/sh", str(script)],
            cwd=tmp_path,
            env={"PATH": str(tools), "REAPOCH_SYSFS_ROOT": str(sysfs)},
            capture_output=True,
            text=True,
        )
        assert result.returncode == 2 and "No Intel GPU" in result.stderr
        assert sorted(p.name for p in tmp_path.iterdir()) == ["sys", "tools"]


# What intel.sh says once its checks pass, in a folder that lacks the kit's files.
PAST_THE_CHECKS = "Put exactly one reapoch wheel"


def _intel_checks_only(kit: Path, lspci_lines: list[str] | None, **env: str):
    """Run intel.sh on a stand-in Intel display device, in a folder without the kit's files."""
    tools = kit / "tools"
    tools.mkdir(parents=True)
    write_tool(tools, "uname", 'import sys\nprint("Linux" if sys.argv[1] == "-s" else "x86_64")\n')
    write_tool(tools, "cat", FAKE_CAT)
    if lspci_lines is not None:
        write_tool(tools, "lspci", _fake_lspci(lspci_lines))
    _write_text(kit / "sys/class/drm/card0/device/vendor", "0x8086\n")
    _write_text(kit / "sys/class/drm/card0/device/class", "0x030000\n")
    (kit / "lib").mkdir()
    return subprocess.run(
        ["/bin/sh", str(REMOTE_CHECK / "intel.sh")],
        cwd=kit,
        env={
            "PATH": str(tools),
            "REAPOCH_SYSFS_ROOT": str(kit / "sys"),
            "REAPOCH_LIB_DIRS": str(kit / "lib"),
            **env,
        },
        capture_output=True,
        text=True,
    )


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell bootstrap uses sh")
@pytest.mark.parametrize(
    ("devices", "accepted"),
    [
        ([("Alder Lake-S GT1 [UHD Graphics 770]", VGA)], False),
        ([("TigerLake-LP GT2 [Iris Xe Graphics]", VGA)], False),
        ([("DG1 [Iris Xe MAX Graphics]", VGA)], False),
        ([("DG2 [Arc A770]", VGA)], True),
        ([("Battlemage G21 [Intel Graphics]", VGA)], True),
        ([("Meteor Lake-P [Intel Arc Graphics]", VGA)], True),
        ([("ATS-M [Data Center GPU Flex 170]", DISPLAY)], True),
        ([("Ponte Vecchio XL (2 Tile)", DISPLAY)], True),
        ([("Raptor Lake-S GT1 [UHD Graphics 770]", VGA), ("DG2 [Arc A380]", VGA)], True),
    ],
)
def test_intel_bootstrap_takes_only_discrete_and_data_centre_gpus(tmp_path, devices, accepted):
    """UHD and Iris graphics are turned away by name before anything is downloaded."""
    result = _intel_checks_only(tmp_path, [_lspci_line(name, kind) for name, kind in devices])
    assert result.returncode == 2
    if accepted:
        assert PAST_THE_CHECKS in result.stderr, result.stderr
    else:
        assert PAST_THE_CHECKS not in result.stderr
        found = f"Found Intel Corporation {devices[0][0]}, which this check does not support"
        assert found in result.stderr, result.stderr
        assert "integrated UHD and Iris graphics are not supported" in result.stderr
        assert "REAPOCH_ANY_INTEL_GPU=1 sh intel.sh" in result.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["lib", "sys", "tools"]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell bootstrap uses sh")
def test_intel_bootstrap_lets_a_gpu_past_the_name_check_when_asked(tmp_path):
    uhd = [_lspci_line("Alder Lake-S GT1 [UHD Graphics 770]")]
    asked = _intel_checks_only(tmp_path / "asked", uhd, REAPOCH_ANY_INTEL_GPU="1")
    assert PAST_THE_CHECKS in asked.stderr, asked.stderr
    # Without lspci the GPU's name is not known: the script says what to install, or how past.
    no_lspci = _intel_checks_only(tmp_path / "no-lspci", None)
    assert no_lspci.returncode == 2 and "pciutils" in no_lspci.stderr
    assert "REAPOCH_ANY_INTEL_GPU=1 sh intel.sh" in no_lspci.stderr
    no_lspci = _intel_checks_only(tmp_path / "no-lspci-asked", None, REAPOCH_ANY_INTEL_GPU="1")
    assert PAST_THE_CHECKS in no_lspci.stderr, no_lspci.stderr
    # sysfs has an Intel display device that lspci does not list.
    unlisted = _intel_checks_only(tmp_path / "unlisted", [])
    assert unlisted.returncode == 2 and "lspci lists no Intel display controller" in unlisted.stderr
    assert PAST_THE_CHECKS not in unlisted.stderr


def test_intel_powershell_syntax():
    ps_exe = shutil.which("pwsh") or shutil.which("powershell")
    if ps_exe is None:
        pytest.skip("PowerShell is not on PATH")
    script = Path(__file__).resolve().parents[1] / "scripts/remote_check/intel.ps1"
    env = os.environ.copy()
    env["REAPOCH_PS1_PATH"] = str(script)
    check = (
        "$errors = $null; "
        "$null = [System.Management.Automation.Language.Parser]::ParseFile("
        "$env:REAPOCH_PS1_PATH, [ref]$null, [ref]$errors); "
        "if ($errors -and $errors.Count -gt 0) { "
        "$errors | ForEach-Object { [Console]::Error.WriteLine($_.Message) }; exit 1 }"
    )
    result = subprocess.run(
        [ps_exe, "-NoProfile", "-NonInteractive", "-Command", check],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_intel_powershell_avoids_what_windows_powershell_5_1_does_differently():
    """Checked by reading the script, so that it is checked where no PowerShell is installed.

    Windows PowerShell 5.1 passes the double quotes inside an argument on unescaped, so no
    Python source may go to `python -c`; and `$env:X = ''` removes X there, so the script
    removes TT_PROJECT_DIR outright, as intel.sh does.
    """
    script = (REMOTE_CHECK / "intel.ps1").read_text(encoding="utf-8")
    assert re.search(r"-c\s+\$", script) is None
    assert "Remove-Item -LiteralPath Env:TT_PROJECT_DIR" in script
    assert re.search(r"\$env:TT_PROJECT_DIR\s*=", script) is None


# PowerShell 7, and Windows PowerShell 5.1, which the kit's usage line names.
POWERSHELLS = ["pwsh", "powershell"]


def _intel_ps1_function(shell: str, function: str, call: str, **env: str):
    """Define one function of intel.ps1 in `shell`, then run `call`.

    The script as a whole stops anywhere but on 64-bit Windows, so its parts are run alone.
    """
    exe = shutil.which(shell)
    if exe is None:
        pytest.skip(f"{shell} is not on PATH")
    define = (
        "$errors = $null; "
        "$ast = [System.Management.Automation.Language.Parser]::ParseFile("
        "$env:REAPOCH_PS1_PATH, [ref]$null, [ref]$errors); "
        "$found = $ast.Find({ param($node) "
        "$node -is [System.Management.Automation.Language.FunctionDefinitionAst] "
        "-and $node.Name -eq $env:REAPOCH_PS1_FUNCTION }, $true); "
        ". ([scriptblock]::Create($found.Extent.Text)); "
    )
    return subprocess.run(
        [exe, "-NoProfile", "-NonInteractive", "-Command", define + call],
        env={
            **os.environ,
            "REAPOCH_PS1_PATH": str(REMOTE_CHECK / "intel.ps1"),
            "REAPOCH_PS1_FUNCTION": function,
            **env,
        },
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize("shell", POWERSHELLS)
def test_intel_powershell_takes_only_discrete_and_data_centre_gpus(shell):
    names = {
        "Intel(R) Arc(TM) A770 Graphics": True,
        "Intel(R) Arc(TM) B580 Graphics": True,
        "Intel(R) Arc(TM) 140V GPU (16GB)": True,
        "Intel(R) Data Center GPU Flex 170": True,
        "Intel(R) Data Center GPU Max 1100": True,
        "Intel(R) UHD Graphics 770": False,
        "Intel(R) Iris(R) Xe Graphics": False,
        "Intel(R) Iris(R) Xe MAX Graphics": False,
    }
    call = (
        "foreach ($name in $env:REAPOCH_GPU_NAMES -split ';') { "
        "$lines = @(Get-IntelGpuProblem @([pscustomobject]@{ Name = $name })); "
        "'{0}=>{1}' -f $name, ($lines -join ' ') }"
    )
    result = _intel_ps1_function(
        shell, "Get-IntelGpuProblem", call, REAPOCH_GPU_NAMES=";".join(names)
    )
    assert result.returncode == 0, result.stderr
    answers = dict(line.split("=>", 1) for line in result.stdout.splitlines() if "=>" in line)
    for name, accepted in names.items():
        if accepted:
            assert answers[name] == "", name
        else:
            assert answers[name].startswith(f"Found {name}, which this check does not support")
            assert "integrated UHD and Iris graphics are not supported" in answers[name]
            assert "$env:REAPOCH_ANY_INTEL_GPU = '1'" in answers[name]

    call = (
        "Get-IntelGpuProblem @([pscustomobject]@{ Name = 'Another Vendor GPU' }); "
        "$uhd = [pscustomobject]@{ Name = 'Intel(R) UHD Graphics 770' }; "
        "'lines when asked: ' + @(Get-IntelGpuProblem @($uhd)).Count"
    )
    result = _intel_ps1_function(shell, "Get-IntelGpuProblem", call, REAPOCH_ANY_INTEL_GPU="1")
    assert result.returncode == 0, result.stderr
    assert "No Intel GPU found (Win32_VideoController names: Another Vendor GPU)." in result.stdout
    assert "lines when asked: 0" in result.stdout


@pytest.mark.parametrize("shell", POWERSHELLS)
def test_intel_powershell_writes_config_without_python_on_the_command_line(tmp_path, shell):
    """The source reaches Python in a file, and config.json comes without a byte-order mark.

    job.py reads config.json as plain UTF-8, and Python's JSON reader rejects the mark.
    """
    call = (
        # How Windows PowerShell 5.1 passes arguments, in PowerShell 7.3 and later.
        "$PSNativeCommandArgumentPassing = 'Legacy'; "
        "Write-KitConfig -Python $env:REAPOCH_PYTHON -Kit $env:REAPOCH_KIT; exit $LASTEXITCODE"
    )
    result = _intel_ps1_function(
        shell,
        "Write-KitConfig",
        call,
        REAPOCH_PYTHON=sys.executable,
        REAPOCH_KIT=str(tmp_path),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    raw = (tmp_path / "config.json").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    config = json.loads(raw.decode("utf-8"))
    assert (config["backend"], config["quick"]) == ("xpu", True)
    for key, name in (("work", "work"), ("out", "results.zip"), ("examples_zip", "examples.zip")):
        assert Path(config[key]).name == name
        assert Path(config[key]).parent.resolve() == tmp_path.resolve()
    assert not (tmp_path / "write-config.py").read_bytes().startswith(b"\xef\xbb\xbf")


@pytest.mark.parametrize("prop_kind", ["object", "mapping"])
@pytest.mark.parametrize("mem_fails", [False, True])
def test_job_xpu_machine_info_records_fields_and_skips_telemetry(
    tmp_path, monkeypatch, prop_kind, mem_fails
):
    job = _load_remote_check_job()
    fake_site = tmp_path / "fake_site"
    fake_site.mkdir()
    props_code = (
        "SimpleNamespace(driver_version='32.0.1', total_memory=8*1024**3, "
        "has_fp64=False, has_fp16=True)"
        if prop_kind == "object"
        else "{'driver_version': '32.0.1', 'total_memory': 8*1024**3, "
        "'has_fp64': False, 'has_fp16': True}"
    )
    mem_code = (
        "raise RuntimeError('mem query failed')"
        if mem_fails
        else "return (3 * 1024**3, 8 * 1024**3)"
    )
    (fake_site / "torch.py").write_text(
        f"""from types import SimpleNamespace

__version__ = "2.15.0+xpu"
version = SimpleNamespace(cuda=None)
cuda = SimpleNamespace(is_available=lambda: False)
backends = SimpleNamespace(mps=SimpleNamespace(is_built=lambda: False, is_available=lambda: False))

class _Xpu:
    @staticmethod
    def is_available():
        return True

    @staticmethod
    def get_device_name(idx=0):
        return "Intel Arc Fake"

    @staticmethod
    def get_device_properties(idx=0):
        return {props_code}

    @staticmethod
    def mem_get_info(idx=0):
        {mem_code}

    @staticmethod
    def power_draw(*a, **k):
        raise AssertionError("power_draw must never be called")

    @staticmethod
    def utilization(*a, **k):
        raise AssertionError("utilization must never be called")

    @staticmethod
    def temperature(*a, **k):
        raise AssertionError("temperature must never be called")

xpu = _Xpu()
""",
        encoding="utf-8",
    )

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(job.shutil, "which", lambda name: None)
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(fake_site)
    env["PYTORCH_ENABLE_XPU_FALLBACK"] = "1"
    env["PYTORCH_DEBUG_XPU_FALLBACK"] = "1"

    job._step_machine_info(results_dir, env, "xpu", sys_root=tmp_path / "sys")
    machine_txt = (results_dir / "machine.txt").read_text(encoding="utf-8")
    assert "Intel Arc Fake" in machine_txt

    xpu_machine = json.loads((results_dir / "xpu_machine.json").read_text(encoding="utf-8"))
    assert xpu_machine["xpu_available"] is True
    assert xpu_machine["device_name"] == "Intel Arc Fake"
    assert xpu_machine["driver_version"] == "32.0.1"
    assert xpu_machine["has_fp64"] is False
    assert xpu_machine["has_fp16"] is True
    assert xpu_machine["xpu_fallback_env"] == "1"
    assert xpu_machine["xpu_debug_fallback_env"] == "1"
    assert xpu_machine["get_device_properties"]["kind"] == prop_kind
    assert set(xpu_machine["get_device_properties"]["fields"]) >= {
        "driver_version",
        "has_fp16",
        "has_fp64",
        "total_memory",
    }
    if mem_fails:
        assert xpu_machine["mem_get_info"]["values"] is None
        assert "mem query failed" in xpu_machine["mem_get_info"]["error"]
    else:
        assert xpu_machine["mem_get_info"]["values"] == [3 * 1024**3, 8 * 1024**3]
        assert xpu_machine["mem_get_info"]["error"] is None


def test_job_intel_hwmon_lists_readable_and_unreadable_one_value_each(tmp_path, monkeypatch):
    job = _load_remote_check_job()
    sys_root = tmp_path / "sys"
    card0 = sys_root / "class/drm/card0/device"
    _write_text(card0 / "vendor", "0x8086\n")
    _write_text(card0 / "class", "0x030000\n")
    _write_text(card0 / "hwmon/hwmon0/name", "i915\n")
    _write_text(card0 / "hwmon/hwmon0/temp1_input", "42000\n99999\n")
    _write_text(card0 / "hwmon/hwmon0/energy1_input", "123456\n")
    (card0 / "hwmon/hwmon0/subdir").mkdir()

    # Connectors and non-Intel cards must be ignored.
    _write_text(sys_root / "class/drm/card0-DP-1/device/vendor", "0x8086\n")
    _write_text(sys_root / "class/drm/card0-DP-1/device/hwmon/hwmon9/name", "ignored\n")
    _write_text(sys_root / "class/drm/card1/device/vendor", "0x10de\n")
    _write_text(sys_root / "class/drm/card1/device/hwmon/hwmon1/name", "nvidia\n")

    orig_open = Path.open

    def guarded_open(self, *args, **kwargs):
        if self.name == "energy1_input":
            raise PermissionError("root only")
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    hwmon = job._probe_intel_hwmon(sys_root)
    assert len(hwmon["cards"]) == 1 and hwmon["cards"][0]["card"] == "card0"
    by_name = {entry["name"]: entry for entry in hwmon["sensors"]}
    assert set(by_name) == {"energy1_input", "name", "temp1_input"}
    assert by_name["name"]["readable"] is True and by_name["name"]["value"] == "i915"
    assert by_name["temp1_input"]["readable"] is True
    assert by_name["temp1_input"]["value"] == "42000"
    assert by_name["energy1_input"]["readable"] is False
    assert by_name["energy1_input"]["value"] is None
    assert "PermissionError" in by_name["energy1_input"]["error"]


@pytest.mark.parametrize("smoke_rc", [0, 1])
def test_job_xpu_smoke_records_scaler_and_fallback_warnings(tmp_path, monkeypatch, smoke_rc):
    job = _load_remote_check_job()
    fake_site = tmp_path / "fake_site"
    (fake_site / "training_tracker/torch").mkdir(parents=True)
    (fake_site / "training_tracker/__init__.py").write_text("", encoding="utf-8")
    (fake_site / "training_tracker/torch/__init__.py").write_text("", encoding="utf-8")
    (fake_site / "training_tracker/torch/smoke.py").write_text(
        """import warnings

def run_smoke(backend=None, compile_probe=False):
    warnings.warn("Aten Op fallback from XPU to CPU happens. Exact detail.", UserWarning)
    return {
        "ok": True,
        "backend": "xpu",
        "amp": {"supported": True, "grad_scaler": False, "grad_scaler_reason": None},
        "checks": {},
    }
""",
        encoding="utf-8",
    )
    (fake_site / "torch.py").write_text(
        """class _Amp:
    @staticmethod
    def GradScaler(device_type):
        raise RuntimeError("xpu scaler unavailable")

amp = _Amp()
""",
        encoding="utf-8",
    )

    tt_home = tmp_path / "tt_home"
    (tt_home / "cache").mkdir(parents=True)
    (tt_home / "cache/smoke-xpu.json").write_text(
        json.dumps(
            {
                "ok": smoke_rc == 0,
                "amp": {"supported": True, "grad_scaler": False, "grad_scaler_reason": None},
            }
        ),
        encoding="utf-8",
    )
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    env = os.environ.copy()
    env["TT_HOME"] = str(tt_home)
    env["PYTHONPATH"] = str(fake_site)

    smoke_cmd = f"print('doctor smoke rc={smoke_rc}'); raise SystemExit({smoke_rc})"
    monkeypatch.setattr(job, "_tt_cmd", lambda *args: [sys.executable, "-c", smoke_cmd])
    cfg = job.CheckConfig(
        work=tmp_path / "work",
        out=tmp_path / "results.zip",
        wheel=None,
        examples_zip=None,
        backend="xpu",
        quick=True,
        seeds=[0],
        epochs=2,
        base=8,
        config_source="test",
    )
    if smoke_rc != 0:
        with pytest.raises(job.StepFailure):
            job._step_smoke(cfg, results_dir, env)
    else:
        job._step_smoke(cfg, results_dir, env)

    xpu_smoke = json.loads((results_dir / "xpu_smoke.json").read_text(encoding="utf-8"))
    assert xpu_smoke["grad_scaler_created"] is False
    assert "grad_scaler=False" in xpu_smoke["grad_scaler_why"]
    assert xpu_smoke["direct_grad_scaler_probe"]["created"] is False
    assert "xpu scaler unavailable" in xpu_smoke["direct_grad_scaler_probe"]["reason"]
    assert xpu_smoke["fallback_warnings"] == [
        "Aten Op fallback from XPU to CPU happens. Exact detail."
    ]


def test_describe_drops_empty_driver_and_zero_vram_allowing_os_fallback(monkeypatch):
    xpu, _ = install_fake(monkeypatch)
    xpu.get_device_properties = lambda device: SimpleNamespace(
        driver_version="", total_memory=0, has_fp64=False, has_fp16=True
    )
    description = XpuBackend().describe("xpu:0")
    assert "driver" not in description
    assert "vram_total_mb" not in description
    assert description["has_fp64"] is False and description["has_fp16"] is True


def test_empty_driver_and_zero_vram_fall_back_to_the_operating_system(monkeypatch):
    # Its own test: the stand-in module that `install_fake` puts in place of torch is
    # what `importorskip` would find, so the real import has to come first.
    torch = pytest.importorskip("torch")
    import training_tracker.torch as helpers

    xpu, _ = fake_xpu()
    xpu.get_device_properties = lambda device: {"driver_version": "   ", "total_memory": 0}
    monkeypatch.setattr(torch, "xpu", xpu)
    monkeypatch.setattr(
        helpers, "system_info", lambda: {"gpu_driver": "os-driver", "gpu_vram_mb": 16384}
    )
    monkeypatch.setattr(helpers, "load_machine_config", lambda: {})
    info = helpers.select_device(backend="xpu", strict=True, probe=False)
    assert info.driver == "os-driver"
    assert info.vram_total_mb == 16384


def test_synchronize_failure_is_recorded_once_per_run(store, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    import training_tracker as tt
    from training_tracker.store import RunReader

    xpu, _ = fake_xpu()
    xpu.synchronize = fail
    monkeypatch.setattr(torch, "xpu", xpu)
    backend = XpuBackend()
    run = tt.init(project="p", argv=[])
    backend.synchronize(torch.device("xpu", 0))
    backend.synchronize(torch.device("xpu", 0))
    run.finish()
    events = [e for e in RunReader(run.dir).events() if e["type"] == "sync_failed"]
    assert len(events) == 1
    assert events[0]["backend"] == "xpu"
    assert "RuntimeError" in events[0]["message"]
    assert capsys.readouterr().err.count("torch.xpu.synchronize failed") == 1


def test_validate_warns_for_xpu_on_non_intel_gpu(tmp_path):
    tools = tools_for(host_platform())
    tools["venv"] = Tool("venv", sys.executable, ".".join(map(str, sys.version_info[:3])))
    amd = make_machine(tmp_path, tools, find_gpu=lambda: "AMD Radeon RX 5700 XT")
    request, problems = validate_request({"name": "demo", "tool": "uv", "torch": "xpu"}, amd)
    assert problems == [] and request is not None
    assert len(request.warnings) == 1
    assert "Intel GPU" in request.warnings[0]

    intel = make_machine(tmp_path, tools, find_gpu=lambda: "Intel Arc GPU")
    ok_request, ok_problems = validate_request(
        {"name": "demo", "tool": "uv", "torch": "xpu"}, intel
    )
    assert ok_problems == [] and ok_request is not None and ok_request.warnings == ()


def test_capability_cache_key_includes_xpu_fallback_env_vars():
    pytest.importorskip("torch")
    from training_tracker.torch.capabilities import cache_key

    base = cache_key("xpu", {}, "fake")
    with_enable = cache_key("xpu", {"xpu_fallback_env": "1"}, "fake")
    with_debug = cache_key("xpu", {"xpu_debug_fallback_env": "1"}, "fake")
    with_both = cache_key("xpu", {"xpu_fallback_env": "1", "xpu_debug_fallback_env": "1"}, "fake")
    assert len({base, with_enable, with_debug, with_both}) == 4
    assert cache_key("xpu", {"xpu_fallback_env": None}, "fake") == base


@pytest.mark.parametrize("has_fp64", [True, False, None])
def test_smoke_amp_scaler_gated_on_xpu_float64(monkeypatch, has_fp64):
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
    scaler_calls = []
    scaler = SimpleNamespace(
        is_enabled=lambda: True,
        scale=lambda loss: loss,
        step=lambda optimizer: None,
        update=lambda: None,
    )

    def make_scaler(name):
        scaler_calls.append(name)
        return scaler

    def layer(*a, **kw):
        return tensor

    xpu = SimpleNamespace(
        get_device_properties=lambda device: {} if has_fp64 is None else {"has_fp64": has_fp64}
    )
    fake = SimpleNamespace(
        xpu=xpu,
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
        amp=SimpleNamespace(GradScaler=make_scaler),
    )
    monkeypatch.setattr(smoke, "torch", fake)
    monkeypatch.setitem(sys.modules, "torch", fake)
    info = SimpleNamespace(
        device="fake-xpu",
        details={},
        synchronize=lambda: None,
        _backend=SimpleNamespace(autocast_device_type=lambda device: "xpu"),
    )
    result = smoke.amp_benchmark(info, steps=1, warmup=0)
    assert result["supported"] is True
    assert result["grad_scaler"] is (has_fp64 is True)
    if has_fp64 is True:
        assert scaler_calls == ["xpu"]
        assert result["grad_scaler_reason"] is None
    else:
        assert scaler_calls == []
        assert result["grad_scaler_reason"]


@pytest.mark.parametrize("has_fp64", [True, False, None])
def test_trainer_amp_scaler_gated_on_xpu_float64(store, monkeypatch, has_fp64):
    torch = pytest.importorskip("torch")
    import training_tracker as tt
    from training_tracker.store import RunReader
    from training_tracker.torch import BackendInfo
    from training_tracker.trainer import Trainer

    # Load optimiser internals before replacing the device module.
    torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.1)
    xpu, _ = fake_xpu()
    props = {} if has_fp64 is None else {"has_fp64": has_fp64}
    xpu.get_device_properties = lambda device: props
    monkeypatch.setattr(torch, "xpu", xpu)

    scaler_calls = []
    fake_scaler = SimpleNamespace(
        state_dict=lambda: {},
        load_state_dict=lambda s: None,
        is_enabled=lambda: True,
        scale=lambda loss: loss,
        unscale_=lambda optimizer: None,
        step=lambda optimizer: None,
        update=lambda: None,
    )

    def make_scaler(name):
        scaler_calls.append(name)
        return fake_scaler

    monkeypatch.setattr(torch.amp, "GradScaler", make_scaler)
    run = tt.init(project="p", argv=[])
    backend = BackendInfo(
        name="xpu",
        device=torch.device("cpu"),
        device_name="Intel Test GPU",
        driver="test-driver",
        vram_total_mb=8.0,
        framework=f"torch {torch.__version__}",
        requested="xpu",
        selected_by="explicit",
        fallback_from=None,
        capabilities={"amp": True},
        details={"has_fp64": has_fp64} if has_fp64 is not None else {},
        _backend=XpuBackend(),
    )
    model = torch.nn.Linear(2, 1)
    trainer = Trainer(
        run,
        model,
        lambda p: torch.optim.SGD(p, lr=0.1),
        lambda m, b, ctx: m(b).mean(),
        backend=backend,
        amp=True,
    )
    run.finish()
    events = [e for e in RunReader(run.dir).events() if e["type"] == "amp_unavailable"]
    if has_fp64 is True:
        assert trainer.autocast_type == "xpu"
        # One to try a scaled step with, and one to train with.
        assert scaler_calls == ["xpu", "xpu"] and trainer.scaler is fake_scaler
        assert events == []
    else:
        # No scaler, so no float16: an unscaled step would round small gradients to zero.
        assert trainer.autocast_type is None
        assert scaler_calls == [] and trainer.scaler is None
        assert len(events) == 1
        assert events[0]["grad_scaler"] is False
        assert events[0]["grad_scaler_reason"]


def test_seed_everything_seeds_xpu_only_when_in_use(store, monkeypatch):
    torch = pytest.importorskip("torch")
    import training_tracker as tt
    from training_tracker.sdk.run import seed_everything

    monkeypatch.setattr(
        torch, "manual_seed", lambda seed: pytest.fail("must not dispatch seeding to all devices")
    )
    calls = []
    xpu = SimpleNamespace(
        is_available=lambda: calls.append("available") or True,
        is_initialized=lambda: pytest.fail("must not query XPU initialisation"),
        manual_seed_all=lambda seed: calls.append(("seed_all", seed)),
    )
    monkeypatch.setattr(torch, "xpu", xpu)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    # No XPU backend selected and device uninitialised: must not touch or seed XPU.
    assert "torch.xpu" not in seed_everything(1)
    first = torch.rand(3)
    seed_everything(1)
    assert torch.equal(first, torch.rand(3))
    assert calls == []

    # CPU run: must not touch or seed XPU.
    cpu_run = tt.init(project="p", argv=[])
    cpu_run.register_backend({"backend": "cpu"})
    assert "torch.xpu" not in seed_everything(2)
    assert calls == []
    cpu_run.finish()

    # Registered XPU run: seeds XPU.
    xpu_run = tt.init(project="p", argv=[])
    xpu_run.register_backend({"backend": "xpu"})
    assert "torch.xpu" in seed_everything(3)
    assert calls == ["available", ("seed_all", 3)]
    xpu_run.finish()

    # Requested via TT_BACKEND before register_backend: seeds XPU.
    calls.clear()
    monkeypatch.setenv("TT_BACKEND", "xpu")
    assert "torch.xpu" in seed_everything(4)
    assert calls == ["available", ("seed_all", 4)]
    monkeypatch.delenv("TT_BACKEND")

    # Without a selected backend even initialisation must not be queried.
    calls.clear()
    assert "torch.xpu" not in seed_everything(5)
    assert calls == []


@pytest.mark.parametrize("sync_fails", [False, True])
def test_run_smoke_xpu_uses_fake_xpu_for_parity_and_sync(store, monkeypatch, sync_fails):
    torch = pytest.importorskip("torch")
    import training_tracker.torch as helpers
    from training_tracker.torch import smoke

    # Load optimiser internals before replacing the device module.
    torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.1)
    xpu, calls = fake_xpu()
    if sync_fails:
        xpu.synchronize = fail
    monkeypatch.setattr(torch, "xpu", xpu)
    monkeypatch.setattr(helpers, "system_info", lambda: {})
    monkeypatch.setattr(helpers, "load_machine_config", lambda: {})
    monkeypatch.setattr(backends.get("xpu"), "_sync_failed", False)
    monkeypatch.setattr(smoke, "probe", lambda backend, device: {"fp32": True, "amp": True})
    monkeypatch.setattr(smoke, "amp_benchmark", lambda info: {"supported": True})

    orig_tensor_to = torch.Tensor.to
    orig_module_to = torch.nn.Module.to

    def fake_tensor_to(self, *args, **kwargs):
        if args and getattr(args[0], "type", None) == "xpu":
            return self
        return orig_tensor_to(self, *args, **kwargs)

    def fake_module_to(self, *args, **kwargs):
        if args and getattr(args[0], "type", None) == "xpu":
            return self
        return orig_module_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", fake_tensor_to)
    monkeypatch.setattr(torch.nn.Module, "to", fake_module_to)

    result = smoke.run_smoke("xpu")
    assert result["backend"] == "xpu"
    assert result["checks"]["matmul_parity"]["ok"] is True
    assert result["checks"]["conv2d_parity"]["ok"] is True
    assert result["checks"]["training_parity"]["ok"] is True
    assert result["checks"]["convnet_parity"]["ok"] is True
    assert result["checks"]["memory_stats"]["ok"] is True
    assert result["checks"]["synchronize"]["ok"] is (not sync_fails)
    assert result["ok"] is (not sync_fails)
    assert all(name != "forbidden telemetry" for name, _ in calls)


def test_landscape_resets_and_reads_xpu_peak_memory(monkeypatch):
    torch = pytest.importorskip("torch")
    from training_tracker.analysis import landscape

    calls = []
    allocated = [100]
    peak = [100]

    def reset_peak(device):
        calls.append(("reset_peak", device))
        peak[0] = allocated[0]

    xpu = SimpleNamespace(
        mem_get_info=lambda device: calls.append(("mem_get_info", device)) or (1000, 2000),
        memory_allocated=lambda device: calls.append(("allocated", device)) or allocated[0],
        reset_peak_memory_stats=reset_peak,
        max_memory_allocated=lambda device: calls.append(("max_allocated", device)) or peak[0],
    )
    monkeypatch.setattr(torch, "xpu", xpu)

    def fake_eval(*args, **kwargs):
        peak[0] = 350
        return 0.5

    monkeypatch.setattr(landscape, "evaluate_loss", fake_eval)
    device = torch.device("xpu", 0)
    used = landscape._forward_bytes(torch.nn.Linear(2, 1), lambda m, b: m(b).mean(), [], device)
    assert used == 250
    assert landscape._auto_chunk(device, used) == 1
    assert calls == [
        ("allocated", device),
        ("reset_peak", device),
        ("max_allocated", device),
        ("mem_get_info", device),
    ]


def test_cli_and_smoke_help_include_xpu(capsys):
    from training_tracker.launcher import cli

    parser = cli.build_parser()
    sub = next(a for a in parser._actions if getattr(a, "choices", None) and "run" in a.choices)
    assert "xpu" in sub.choices["run"].format_help()

    pytest.importorskip("torch")
    from training_tracker.torch import smoke

    with pytest.raises(SystemExit):
        smoke.main(["--help"])
    assert "xpu" in capsys.readouterr().out


def test_a_failed_synchronise_is_answered_so_the_timer_can_mark_it():
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from training_tracker.torch import BackendInfo

    waited = []
    backend = SimpleNamespace(synchronize=waited.append, _sync_failed=True)
    info = SimpleNamespace(_backend=backend, device="xpu:0")
    assert BackendInfo.synchronize(info) is False
    backend._sync_failed = False
    assert BackendInfo.synchronize(info) is True
    # A backend that keeps no such record waited as far as anyone can tell.
    assert (
        BackendInfo.synchronize(
            SimpleNamespace(_backend=SimpleNamespace(synchronize=waited.append), device="cpu")
        )
        is True
    )
    assert waited == ["xpu:0", "xpu:0", "cpu"]


@pytest.mark.parametrize("fault", ["disabled", "raises", "cannot unscale"])
def test_trainer_on_xpu_trains_in_full_precision_when_its_scaler_does_not_work(
    store, monkeypatch, fault
):
    torch = pytest.importorskip("torch")
    import training_tracker as tt
    from training_tracker.store import RunReader
    from training_tracker.torch import BackendInfo
    from training_tracker.trainer import Trainer

    torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.1)
    xpu, _ = fake_xpu()
    xpu.get_device_properties = lambda device: {"has_fp64": True}
    monkeypatch.setattr(torch, "xpu", xpu)

    def cannot(optimizer):
        raise RuntimeError("unscale_ needs float64")

    def make_scaler(name):
        if fault == "raises":
            raise RuntimeError("xpu scaler unavailable")
        return SimpleNamespace(
            is_enabled=lambda: fault != "disabled",
            scale=lambda loss: loss,
            unscale_=cannot,
            step=lambda optimizer: None,
            update=lambda: None,
        )

    monkeypatch.setattr(torch.amp, "GradScaler", make_scaler)
    run = tt.init(project="p", argv=[])
    backend = BackendInfo(
        name="xpu",
        device=torch.device("cpu"),
        device_name="Intel Test GPU",
        driver="test-driver",
        vram_total_mb=8.0,
        framework=f"torch {torch.__version__}",
        requested="xpu",
        selected_by="explicit",
        fallback_from=None,
        capabilities={"amp": True},
        details={"has_fp64": True},
        _backend=XpuBackend(),
    )
    # The device says it has float64, and the scaler still does not work: no float16 then.
    trainer = Trainer(
        run,
        torch.nn.Linear(2, 1),
        lambda p: torch.optim.SGD(p, lr=0.1),
        lambda m, b, ctx: m(b).mean(),
        backend=backend,
        amp=True,
    )
    run.finish()
    assert trainer.autocast_type is None and trainer.scaler is None
    (event,) = [e for e in RunReader(run.dir).events() if e["type"] == "amp_unavailable"]
    assert event["grad_scaler"] is False and event["grad_scaler_reason"]
