"""Regressions for container descriptions and remote command construction."""

import importlib
import importlib.util
import os
import shlex
import sys
from types import SimpleNamespace
from urllib.parse import quote

import pytest

from training_tracker.envs import tools
from training_tracker.probes import cpu, hardware
from training_tracker.remote.transport import parse_url


def write(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


@pytest.fixture
def linux_tree(tmp_path, monkeypatch):
    proc, cg, sysfs = (tmp_path / name for name in ("proc", "cgroup", "sys"))
    write(proc, "cpuinfo", "model name: Test CPU\n")
    write(proc, "meminfo", "MemTotal: 8388608 kB\n")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(4)), raising=False)
    monkeypatch.setattr(hardware.platform, "release", lambda: "test-kernel")
    monkeypatch.setattr(hardware.os, "cpu_count", lambda: 16)
    read_first = hardware._read_first
    monkeypatch.setattr(
        hardware,
        "_read_first",
        lambda path: read_first(proc / path.name if str(path).startswith("/proc/") else path),
    )
    if hasattr(hardware, "linux_limits"):
        monkeypatch.setattr(hardware, "linux_limits", lambda *args: cpu.linux_limits(proc, cg))
    return proc, cg, sysfs


@pytest.mark.parametrize("v2", [True, False])
def test_container_limits(linux_tree, monkeypatch, v2):
    proc, cg, sysfs = linux_tree
    write(proc, "self/cgroup", "0::/job\n" if v2 else "2:cpu,cpuacct:/job\n3:memory:/job\n")
    entries = (
        {
            "job/memory.max": "2097152",
            "job/memory.current": "1048576",
            "job/cpu.max": "150000 100000",
        }
        if v2
        else {
            "memory/job/memory.limit_in_bytes": "2097152",
            "memory/job/memory.usage_in_bytes": "1048576",
            "cpu,cpuacct/job/cpu.cfs_quota_us": "150000",
            "cpu,cpuacct/job/cpu.cfs_period_us": "100000",
        }
    )
    for key, value in entries.items():
        write(cg, key, value)
    monkeypatch.setattr(cpu.sys, "platform", "linux")
    monkeypatch.setattr(cpu.CpuProbe, "_cpu_util", lambda _: 25)
    monkeypatch.setattr(cpu.CpuProbe, "_ram", lambda _: (10, 20))
    sample = cpu.CpuProbe(proc, cg).sample()
    assert sample == {
        "cpu/util": 25.0,
        "ram/used_mb": 10.0,
        "ram/total_mb": 20.0,
        "cpu/usable_count": 1.5,
        "ram/limit_mb": 2.0,
        "ram/cgroup_used_mb": 1.0,
    }
    info = hardware._linux_info(sysfs, (), lambda: {}, proc, cg)
    assert info["cpu_threads"] == 16
    assert info["cpu_usable_threads"] == 1.5


@pytest.mark.parametrize(
    "limit,quota", [("max", "max 100000"), (str(2**63 - 4096), "-1 100000"), ("broken", "1 0")]
)
def test_unlimited_or_malformed_cgroups(linux_tree, limit, quota):
    proc, cg, _ = linux_tree
    write(proc, "self/cgroup", "0::/job\n")
    write(cg, "job/memory.max", limit)
    write(cg, "job/memory.current", "1024")
    write(cg, "job/cpu.max", quota)
    assert cpu.linux_limits(proc, cg) == {"cpu/usable_count": 4.0}


def test_v1_unlimited(linux_tree):
    proc, cg, _ = linux_tree
    write(proc, "self/cgroup", "1:memory:/job\n2:cpu:/job\n")
    write(cg, "memory/job/memory.limit_in_bytes", str(2**63 - 4096))
    write(cg, "cpu/job/cpu.cfs_quota_us", "-1")
    write(cg, "cpu/job/cpu.cfs_period_us", "100000")
    assert cpu.linux_limits(proc, cg) == {"cpu/usable_count": 4.0}


@pytest.mark.parametrize("drm", [True, False])
@pytest.mark.parametrize("version", ["580.82.07", None])
def test_nvidia_driver_and_compute_only(linux_tree, monkeypatch, drm, version):
    proc, cg, sysfs = linux_tree
    if drm:
        write(sysfs, "class/drm/card0/device/vendor", "0x10de")
        write(sysfs, "class/drm/card0/device/device", "0x1234")
    if version:
        write(sysfs, "module/nvidia/version", version)
    calls = []

    def nvidia():
        calls.append(1)
        return {"name": "Test NVIDIA", "vram_total_mb": 8192}

    info = hardware._linux_info(sysfs, (), nvidia)
    assert info["gpu"] == "Test NVIDIA"
    assert info["gpu_vram_mb"] == 8192
    assert calls == [1]
    assert ("gpu_pci_id" in info) == drm
    assert info["gpu_driver_fingerprint"] == (f"nvidia {version}" if version else "test-kernel")
    if version:
        assert info["gpu_driver"] == version
        monkeypatch.setattr(hardware.platform, "release", lambda: "new-test-kernel")
        changed_kernel = hardware._linux_info(sysfs, (), nvidia)
        assert hardware.hardware_fingerprint(info) == hardware.hardware_fingerprint(changed_kernel)
        assert hardware.hardware_fingerprint(info) != hardware.hardware_fingerprint(
            {**info, "gpu_driver_fingerprint": "nvidia 581.0"}
        )


@pytest.mark.parametrize("interpreter", ["/opt/venv/bin/python", "~/venv/bin/python", "python3.12"])
def test_remote_interpreters(interpreter):
    remote = parse_url("ssh://user@[::1]:2222/srv/runs?python=" + quote(interpreter))
    assert remote.host == "::1"
    assert remote.label() == "ssh://user@[::1]:2222/srv/runs"
    command = remote.command()
    # The remote is not trusted: no agent is forwarded, whatever the user's ssh settings say.
    assert command[:-1] == [
        "ssh", "-o", "BatchMode=yes", "-o", "ForwardAgent=no",
        # A pull starts no connection that outlives it.
        "-o", "ControlMaster=no", "-o", "ControlPersist=no", "-p", "2222", "--", "user@::1",
    ]  # fmt: skip
    if interpreter.startswith("~/"):
        assert command[-1].startswith('"$HOME"/venv/bin/python ')
    else:
        assert shlex.split(command[-1])[0] == interpreter


@pytest.mark.parametrize(
    "interpreter", ["-python", "/opt/a b", "~/a;id", "$(id)", "~/a`id`", "~/a|cat", "~/a\npython"]
)
def test_unsafe_interpreters(interpreter):
    with pytest.raises(ValueError):
        parse_url("ssh://host/store?python=" + quote(interpreter, safe=""))


@pytest.mark.parametrize("host", ["[not-ip]", "[::gg]", "-host"])
def test_unsafe_hosts(host):
    with pytest.raises(ValueError):
        parse_url(f"ssh://{host}/store")


def test_missing_ensurepip(monkeypatch, capsys):
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
    monkeypatch.setattr(tools, "on_path", lambda *args: None)
    tool = tools.detect_tools()["venv"]
    assert not tool.available
    assert "python3-venv" in tool.as_dict()["reason"]
    assert "uv" in tool.as_dict()["reason"]
    # The table gives the reason too: Python is installed, so "not installed" would mislead.
    from training_tracker.launcher.cli import main

    assert main(["env", "tools"]) == 0
    assert "python3-venv" in capsys.readouterr().out


def test_ipv6_dashboard_url(tmp_path, monkeypatch, capsys):
    # The server needs FastAPI, which an environment without the `server` extra lacks.
    pytest.importorskip("fastapi")
    app = importlib.import_module("training_tracker.server.app")
    opened = []
    monkeypatch.setattr(app, "create_app", lambda **kwargs: object())
    monkeypatch.setattr(app.envs_api, "find_programs", lambda: None)
    monkeypatch.setattr(app, "tt_home", lambda: tmp_path)
    monkeypatch.setattr(app.webbrowser, "open", opened.append)
    monkeypatch.setattr(app.threading, "Timer", lambda _, fn: SimpleNamespace(start=fn))
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=lambda *a, **kw: None))
    assert app.serve(host="::1") == 0
    assert opened == ["http://[::1]:8765"]
    assert "http://[::1]:8765" in capsys.readouterr().out
