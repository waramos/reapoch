"""Declared precision support uses fake queries, never a device."""

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from training_tracker import torch as tt_torch  # noqa: E402
from training_tracker.backends.base import Backend  # noqa: E402
from training_tracker.backends.cpu import CpuBackend  # noqa: E402
from training_tracker.backends.cuda import CudaBackend, RocmBackend  # noqa: E402
from training_tracker.torch.capabilities import cache_key  # noqa: E402


@pytest.mark.parametrize("capability,native", [((7, 5), False), ((8, 0), True), ((8, 9), True)])
def test_cuda_declaration(monkeypatch, capability, native):
    indices = []
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda i: indices.append(i) or capability
    )
    assert CudaBackend().bfloat16_support(SimpleNamespace(index=2)) == (
        native,
        ".".join(map(str, capability)),
    )
    assert indices == [2]


@pytest.mark.parametrize("hip", [None, "fake"])
def test_cuda_unknown(monkeypatch, hip):
    monkeypatch.setattr(torch.version, "hip", hip)

    def fail(*args):
        if hip:
            pytest.fail("ROCm must not query CUDA compute capability")
        raise RuntimeError("unavailable")

    monkeypatch.setattr(torch.cuda, "get_device_capability", fail)
    assert CudaBackend().bfloat16_support(SimpleNamespace(index=0)) == (None, None)
    assert RocmBackend().bfloat16_support(SimpleNamespace(index=0)) == (None, None)
    assert Backend().bfloat16_support(None) == (None, None)


def test_the_cpu_declares_nothing():
    # A processor's instruction flags say nothing this project has measured, and the
    # warning's advice is about graphics cards.
    assert CpuBackend().bfloat16_support(None) == (None, None)


@pytest.mark.parametrize(
    "native,expected", [(False, torch.float16), (True, torch.bfloat16), (None, torch.bfloat16)]
)
def test_autocast_dtype(native, expected):
    info = SimpleNamespace(capabilities={"bf16": True, "fp16": True, "bf16_native": native})
    assert tt_torch.BackendInfo.autocast_dtype(info) == expected


@pytest.mark.parametrize(
    "caps,expected",
    [
        ({"bf16": False, "fp16": False}, None),
        ({"bf16": False, "fp16": True}, torch.float16),
        ({"bf16": True, "bf16_native": False, "fp16": False}, None),
    ],
)
def test_autocast_failed_probes(caps, expected):
    assert tt_torch.BackendInfo.autocast_dtype(SimpleNamespace(capabilities=caps)) == expected


def test_select_uses_old_cache(monkeypatch, tmp_path):
    from training_tracker.torch import capabilities as cp

    class FakeBackend(CpuBackend):
        name = "cuda"

        def describe(self, device):
            return {"device_name": "fixture card", "driver": "fixture", "vram_total_mb": 100}

        def bfloat16_support(self, device):
            return False, "7.5"

    backend = FakeBackend()
    monkeypatch.setattr(tt_torch._backends, "resolve", lambda *a: (backend, "explicit", None))
    monkeypatch.setattr(tt_torch, "system_info", lambda: {})
    monkeypatch.setattr(tt_torch, "load_machine_config", lambda: {})
    monkeypatch.setattr(cp, "capabilities_dir", lambda: tmp_path)
    monkeypatch.setattr(cp, "probe", lambda *a: pytest.fail("old cache should be used"))
    key = cache_key("cuda", backend.describe(None), f"torch {torch.__version__}")
    (tmp_path / f"{key}.json").write_text(
        json.dumps({"device": "cpu", "capabilities": {"bf16": True}}), encoding="utf-8"
    )
    recorded = []
    run = SimpleNamespace(
        config={}, register_backend=lambda descriptor, **kw: recorded.append(descriptor)
    )
    monkeypatch.setattr(tt_torch, "_watch_cpu_fallback", lambda r: None)
    for _ in range(2):
        info = tt_torch.select_device(run, strict=True)
        assert info.capabilities == {"bf16": True, "bf16_native": False}
        assert info.details["compute_capability"] == "7.5"
        assert recorded[-1]["compute_capability"] == "7.5"
        assert recorded[-1]["capabilities"]["bf16_native"] is False


@pytest.mark.parametrize(
    "native,passed,emulated",
    [(False, True, True), (True, True, False), (None, True, False), (False, False, False)],
)
def test_doctor_capability_lines(monkeypatch, tmp_path, capsys, native, passed, emulated):
    from training_tracker.launcher import cli

    monkeypatch.setenv("TT_HOME", str(tmp_path))
    monkeypatch.setattr("training_tracker.probes.hardware.system_info", lambda **kw: {})
    monkeypatch.setattr("training_tracker.probes.probe_candidates", lambda: [])
    monkeypatch.setattr("training_tracker.probes.sample_once", lambda *a: {})
    monkeypatch.setattr(cli, "_doctor_packages", lambda: [])
    monkeypatch.setattr(cli.time, "sleep", lambda t: None)
    monkeypatch.setattr(cli, "require_yes", lambda *a: True)
    monkeypatch.setattr(cli.envspec, "configured_backends", lambda: {})
    monkeypatch.setattr(
        cli,
        "_smoke",
        lambda *a: {
            "ok": True,
            "capabilities": {"bf16": passed, "bf16_native": native, "fp16": True},
        },
    )
    assert cli.main(["doctor", "--smoke", "--backend", "cuda"]) == 0
    line = next(line for line in capsys.readouterr().out.splitlines() if "capabilities:" in line)
    assert ("bf16 (emulated)" in line) is emulated
    assert "bf16_native" not in line
    assert "fp16=yes" in line


def test_probe_includes_declaration_for_doctor(monkeypatch):
    from training_tracker.torch import capabilities as cp

    backend = Backend()
    backend.bfloat16_support = lambda d: (False, "7.5")
    monkeypatch.setattr(cp, "_run_child", lambda *a: ({"bf16": True}, 0))
    result = cp.probe(backend, SimpleNamespace(index=0))
    assert result["bf16_native"] is False


@pytest.mark.parametrize("raises", [False, True])
def test_select_without_probe_and_failed_declaration(monkeypatch, raises):
    class FakeBackend(CpuBackend):
        def describe(self, device):
            return {"device_name": "fixture CPU"}

        def bfloat16_support(self, device):
            if raises:
                raise RuntimeError("query failed")
            return True, None

    monkeypatch.setattr(tt_torch._backends, "resolve", lambda *a: (FakeBackend(), "explicit", None))
    monkeypatch.setattr(tt_torch, "system_info", lambda: {})
    monkeypatch.setattr(tt_torch, "load_machine_config", lambda: {})
    monkeypatch.setattr(tt_torch, "get_capabilities", lambda *a: pytest.fail("probe=False"))
    info = tt_torch.select_device(strict=True, probe=False)
    assert info.capabilities["bf16_native"] is (None if raises else True)
    assert "compute_capability" not in info.details


def test_doctor_offers_no_speed_where_no_gradient_scaler_works(monkeypatch, tmp_path, capsys):
    from training_tracker.launcher import cli

    monkeypatch.setenv("TT_HOME", str(tmp_path))
    monkeypatch.setattr("training_tracker.probes.hardware.system_info", lambda **kw: {})
    monkeypatch.setattr("training_tracker.probes.probe_candidates", lambda: [])
    monkeypatch.setattr("training_tracker.probes.sample_once", lambda *a: {})
    monkeypatch.setattr(cli, "_doctor_packages", lambda: [])
    monkeypatch.setattr(cli.time, "sleep", lambda t: None)
    monkeypatch.setattr(cli, "require_yes", lambda *a: True)
    monkeypatch.setattr(cli.envspec, "configured_backends", lambda: {})
    amp = {"supported": True, "fp32_ms": 10.0, "amp_ms": 5.0, "speedup": 2.0}
    unscaled = {"grad_scaler": False, "grad_scaler_reason": "XPU device does not support float64"}
    monkeypatch.setattr(cli, "_smoke", lambda *a: {"ok": True, "amp": {**amp, **unscaled}})
    assert cli.main(["doctor", "--smoke", "--backend", "xpu"]) == 0
    out = capsys.readouterr().out
    # Twice as fast without a scaler is not a speed the Trainer would ever train at.
    assert "worth enabling" not in out and "does not support float64" in out
    assert "trains in full precision" in " ".join(out.split())
    monkeypatch.setattr(cli, "_smoke", lambda *a: {"ok": True, "amp": {**amp, "grad_scaler": True}})
    assert cli.main(["doctor", "--smoke", "--backend", "xpu"]) == 0
    assert "worth enabling" in capsys.readouterr().out
    # Nor where the float16 check itself did not pass, which is what the Trainer goes by.
    failed = {"ok": True, "capabilities": {"amp": False}, "amp": {**amp, "grad_scaler": True}}
    monkeypatch.setattr(cli, "_smoke", lambda *a: failed)
    assert cli.main(["doctor", "--smoke", "--backend", "xpu"]) == 0
    out = capsys.readouterr().out
    assert "worth enabling" not in out and "trains in full precision" in " ".join(out.split())
