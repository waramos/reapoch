"""Pre-flight launcher routing without importing PyTorch."""

import json
import os
from types import SimpleNamespace

import pytest

from training_tracker.launcher import cli, guard, preflight_cli


@pytest.fixture(autouse=True)
def fake_hardware(monkeypatch):
    monkeypatch.setattr("training_tracker.backends.available_backends", lambda: ["cpu"])
    monkeypatch.setattr(
        preflight_cli,
        "scan_hardware",
        lambda **kw: {
            "gpu_total_bytes": 8 * 1024**3 if kw["gpu"] else None,
            "gpu_used_bytes": 0 if kw["gpu"] else None,
            "system_available_bytes": 16 * 1024**3,
            "disk_free_bytes": 20 * 1024**3,
            "source": "fixture",
            "amp_supported": None,
        },
    )


def test_command_routing_and_environment(monkeypatch, tmp_path):
    spec = tmp_path / "analysis_spec.py"
    spec.write_text("# fixture\n", encoding="utf-8")
    monkeypatch.setenv("TT_HOME", str(tmp_path / "store"))
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=9)

    monkeypatch.setattr(preflight_cli.subprocess, "run", run)
    assert (
        cli.main(
            [
                "preflight",
                "--spec",
                str(spec),
                "--batch-size",
                "8",
                "--eval-batch-size",
                "32",
                "--json",
                "model.width=4",
            ]
        )
        == 9
    )
    argv, kw = calls[0]
    assert argv[argv.index("--eval-batch-size") + 1] == "32"
    assert "training_tracker.analysis.preflight_runner" in argv
    assert argv[-2:] == ["--option", "model.width=4"]
    assert kw["env"]["TT_BACKEND"] == "cpu"
    assert kw["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert kw["cwd"] == tmp_path
    assert "preflight" in guard.NO_YES


def test_backend_device_environment(monkeypatch, tmp_path):
    spec = tmp_path / "spec.py"
    spec.write_text("# fixture\n", encoding="utf-8")
    monkeypatch.setenv("TT_HOME", str(tmp_path / "store"))
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(preflight_cli.envspec, "for_backend", lambda b: None)
    calls = []
    monkeypatch.setattr(
        preflight_cli.subprocess,
        "run",
        lambda argv, **kw: calls.append(kw["env"]) or SimpleNamespace(returncode=0),
    )
    for backend in ("rocm", "cpu", "cuda"):
        assert (
            cli.main(["preflight", "--spec", str(spec), "--batch-size", "1", "--backend", backend])
            == 0
        )
        env = calls[-1]
        assert "HIP_VISIBLE_DEVICES" not in env and "ROCR_VISIBLE_DEVICES" not in env
        if backend == "rocm":
            assert "CUDA_VISIBLE_DEVICES" not in env
        else:
            assert env["CUDA_VISIBLE_DEVICES"] == ""


@pytest.mark.parametrize(
    "options",
    [
        ["--batch-size", "1", "--eval-batch-size", "0"],
        ["--batch-size", "0"],
        ["--batch-size", "-1"],
        ["--batch-size", "1", "--optimizer", "wrong"],
        ["--batch-size", "1", "--backend", "unknown_backend"],
        ["--batch-size", "1", "bad.option"],
        ["--batch-size", "1", "a..b=2"],
    ],
)
def test_usage_is_checked_before_child(options, monkeypatch, capsys):
    monkeypatch.setattr(
        preflight_cli.subprocess, "run", lambda *a, **kw: pytest.fail("started child")
    )
    try:
        code = cli.main(["preflight", "--json", *options])
    except SystemExit as exc:
        code = exc.code
    assert code == 2
    captured = capsys.readouterr()
    assert json.loads(captured.out)["error"]["kind"] == "usage"
    assert "Traceback" not in captured.err


def test_like_config_is_handed_to_runner(tmp_path, monkeypatch):
    spec = tmp_path / "spec.py"
    spec.write_text("# fixture\n", encoding="utf-8")
    refs = []
    monkeypatch.setattr(
        cli,
        "_resolve",
        lambda ref: refs.append(ref) or SimpleNamespace(config=lambda: {"base": 16}),
    )
    calls = []
    monkeypatch.setattr(
        preflight_cli.subprocess,
        "run",
        lambda argv, **kw: calls.append((argv, kw)) or SimpleNamespace(returncode=0),
    )
    assert (
        cli.main(
            ["preflight", "--spec", str(spec), "--batch-size", "1", "--like", "sample", "base=32"]
        )
        == 0
    )
    assert refs == ["sample"]
    assert json.loads(calls[0][1]["env"]["TT_PREFLIGHT_CONFIG"]) == {"base": 16}
    assert calls[0][0][-2:] == ["--option", "base=32"]


def test_scan_precedes_hiding_gpu(tmp_path, monkeypatch):
    spec = tmp_path / "spec.py"
    spec.write_text("# fixture\n", encoding="utf-8")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    def scan(**kwargs):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        return {
            "gpu_total_bytes": 8 * 1024**3,
            "gpu_used_bytes": 0,
            "system_available_bytes": 16 * 1024**3,
            "disk_free_bytes": None,
            "source": "fixture",
            "amp_supported": None,
        }

    monkeypatch.setattr(preflight_cli, "scan_hardware", scan)

    def run(argv, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert json.loads(kwargs["env"]["TT_PREFLIGHT_HARDWARE"])["gpu_total_bytes"] == 8 * 1024**3
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(preflight_cli.subprocess, "run", run)
    assert cli.main(["preflight", "--spec", str(spec), "--batch-size", "1"]) == 0


def test_cpu_capacity_scan_skips_gpu_probes(monkeypatch, tmp_path):
    from training_tracker.probes import preflight

    closed = []
    monkeypatch.setenv("TT_HOME", str(tmp_path / "store"))
    monkeypatch.setattr(preflight.sys, "platform", "linux")
    monkeypatch.setattr("training_tracker.probes.default_probes", lambda: pytest.fail("GPU probes"))
    monkeypatch.setattr(
        "training_tracker.probes.cpu.CpuProbe",
        lambda: SimpleNamespace(close=lambda: closed.append(True)),
    )
    monkeypatch.setattr(
        "training_tracker.probes.sample_once",
        lambda probes: {
            "ram/total_mb": 2000,
            "ram/used_mb": 500,
            "ram/limit_mb": 1000,
            "ram/cgroup_used_mb": 600,
        },
    )
    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda path: SimpleNamespace(free=123))
    reading = preflight.scan_hardware(gpu=False)
    assert reading["gpu_total_bytes"] is None
    assert reading["system_available_bytes"] == 400 * 1024**2
    assert reading["disk_free_bytes"] == 123 and closed == [True]


@pytest.mark.parametrize("value", [True, -1, "bad", float("inf"), float("nan")])
def test_invalid_capacity_values_are_ignored(value):
    from training_tracker.probes.preflight import read_hardware

    reading = {
        "gpu_total_bytes": value,
        "gpu_used_bytes": 0,
        "system_available_bytes": None,
        "disk_free_bytes": None,
        "amp_supported": None,
        "source": "fixture",
    }
    assert read_hardware(json.dumps(reading)) is None
