"""ROCm hazards known before any kernel runs: a build without code for the card,
and an architecture override. Everything here runs on the CPU with fakes.

Run with `pixi run -e torch test-torch`.
"""

from __future__ import annotations

import subprocess
import types

import pytest

torch = pytest.importorskip("torch")

import training_tracker as tt  # noqa: E402
from training_tracker import torch as tt_torch  # noqa: E402
from training_tracker.backends import cuda  # noqa: E402
from training_tracker.backends.cpu import CpuBackend  # noqa: E402
from training_tracker.launcher import cli, envspec  # noqa: E402
from training_tracker.store import RunReader  # noqa: E402
from training_tracker.store.compare import summarize  # noqa: E402
from training_tracker.torch import smoke  # noqa: E402

UNSUPPORTED = {
    "device_name": "AMD Radeon RX 5700 XT",
    "gpu_arch": "gfx1010",
    "arch_in_build": False,
    "build_archs": ["gfx1030", "gfx1100"],
}


class FakeRocm(CpuBackend):
    """A backend named rocm that describes a chosen device and computes on the CPU."""

    name = "rocm"

    def __init__(self, description):
        self.description = description

    def describe(self, device):
        return dict(self.description)


def _use(monkeypatch, description):
    backend = FakeRocm(description)
    monkeypatch.setattr(tt_torch._backends, "resolve", lambda *a, **k: (backend, "explicit", None))
    return backend


def test_arch_support_reads_properties_and_arch_list_only(monkeypatch):
    props = types.SimpleNamespace(gcnArchName="gfx1010:xnack-")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["gfx1030", "gfx1100:xnack-"])
    assert cuda.rocm_arch_support(0) == {
        "gpu_arch": "gfx1010",
        "arch_in_build": False,
        "build_archs": ["gfx1030", "gfx1100"],
    }
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["gfx1010", "gfx1030"])
    assert cuda.rocm_arch_support(0)["arch_in_build"] is True


def test_arch_support_is_empty_when_it_cannot_be_read(monkeypatch):
    def broken(index):
        raise RuntimeError("no device")

    monkeypatch.setattr(torch.cuda, "get_device_properties", broken)
    assert cuda.rocm_arch_support(0) == {}


def test_warnings_name_the_missing_arch_and_the_override():
    kinds = [kind for kind, _ in cuda.rocm_warnings(UNSUPPORTED)]
    assert kinds == ["backend_arch_unsupported"]
    message = cuda.rocm_warnings(UNSUPPORTED)[0][1]
    assert "no GPU code for gfx1010" in message and "gfx1030, gfx1100" in message
    override = cuda.rocm_warnings({"gpu_arch": "gfx1030", "arch_in_build": True,
                                   "hsa_override": "10.3.0"})  # fmt: skip
    assert [kind for kind, _ in override] == ["hsa_override"]
    assert "desktop freezes" in override[0][1]
    assert cuda.rocm_warnings({"gpu_arch": "gfx1100", "arch_in_build": True}) == []


def test_unsupported_arch_skips_the_probe_and_fails_the_device_check(store, monkeypatch, capsys):
    _use(monkeypatch, UNSUPPORTED)

    def no_probe(*args, **kwargs):
        raise AssertionError("the capability probe must not start on an unsupported arch")

    monkeypatch.setattr(tt_torch, "get_capabilities", no_probe)
    run = tt.init(project="p", argv=[])
    info = tt_torch.select_device(run, backend="rocm")
    run.finish()
    assert info.capabilities["fp32"] is False
    assert "no GPU code for gfx1010" in info.capabilities["errors"]["fp32"]
    reader = RunReader(run.dir)
    events = [e["type"] for e in reader.events()]
    assert "backend_arch_unsupported" in events
    summary = summarize(reader)
    assert summary["backend_status"] == "failed"
    assert "backend_arch_unsupported" in summary["flags"]
    assert "no GPU code for gfx1010" in capsys.readouterr().err


def test_override_is_warned_and_recorded(store, monkeypatch, capsys):
    _use(monkeypatch, {"gpu_arch": "gfx1030", "arch_in_build": True, "hsa_override": "10.3.0"})
    run = tt.init(project="p", argv=[])
    tt_torch.select_device(run, backend="rocm", probe=False)
    run.finish()
    assert "hsa_override" in summarize(RunReader(run.dir))["flags"]
    assert "HSA_OVERRIDE_GFX_VERSION=10.3.0" in capsys.readouterr().err


def test_smoke_does_not_launch_anything_on_an_unsupported_arch(store, monkeypatch):
    info = types.SimpleNamespace(
        name="rocm",
        device=torch.device("cpu"),
        device_name="AMD Radeon RX 5700 XT",
        driver=None,
        vram_total_mb=None,
        details=dict(UNSUPPORTED),
    )
    monkeypatch.setattr(smoke, "select_device", lambda *a, **k: info)

    def no_probe(*args, **kwargs):
        raise AssertionError("nothing may run on an unsupported arch")

    monkeypatch.setattr(smoke, "probe", no_probe)
    result = smoke.run_smoke("rocm")
    assert result["ok"] is False and result["checks"] == {}
    assert "no GPU code for gfx1010" in result["error"]


def test_doctor_smoke_times_out_as_a_failure(monkeypatch):
    class HangingProcess:
        pid = 12345

        def __init__(self, *args, **kwargs):
            pass

        def communicate(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)
            return "", ""

    monkeypatch.setattr(cli.subprocess, "Popen", HangingProcess)
    monkeypatch.setattr("training_tracker._util.kill_process_tree", lambda proc: None)
    result = cli._smoke("rocm", envspec.EnvSpec("current"), False, timeout=5)
    assert result["ok"] is False
    assert "timed out after 5 s" in result["error"] and "may have hung" in result["error"]
