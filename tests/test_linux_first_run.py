"""Command-line and read-only hardware regressions from the first Linux run."""

from argparse import Namespace
from types import SimpleNamespace

import pytest

from training_tracker._util import atomic_write_json, json_line
from training_tracker.launcher import cli, trace_cli
from training_tracker.probes import hardware
from training_tracker.server.indexer import Indexer
from training_tracker.store.reader import RunReader
from training_tracker.store.summary import summarize


def make_reader(store):
    root = store / "runs" / "20261115-233946-sj9y"
    root.mkdir(parents=True)
    reader = RunReader(root)
    atomic_write_json(reader.paths.run_json, {"name": "example", "created": 100})
    atomic_write_json(reader.paths.status_json, {"state": "running", "started_at": 100})
    return reader


def test_live_progress_shared_by_cli_and_index(store, monkeypatch, capsys):
    reader = make_reader(store)
    reader.paths.scalars.parent.mkdir(exist_ok=True)
    reader.paths.scalars.write_text(json_line({"step": 42, "t": 110, "m": {"loss": 1}}) + "\n")
    monkeypatch.setattr("training_tracker.store.summary.time.time", lambda: 120)
    assert summarize(reader)["last_step"] == 42
    assert summarize(reader)["duration_s"] == 20
    cli.cmd_ls(Namespace(project=None, all=False, state=None, limit=20, json=True))
    assert '"last_step": 42' in capsys.readouterr().out
    index = Indexer(store)
    try:
        index.poll()
        assert index.row(reader.id)["last_step"] == 42
        monkeypatch.setattr("training_tracker.store.summary.time.time", lambda: 130)
        index.poll()
        assert index.row(reader.id)["duration_s"] == 30
        atomic_write_json(
            reader.paths.status_json,
            {
                "state": "finished",
                "started_at": 100,
                "ended_at": 125,
                "last_step": 45,
            },
        )
        index.poll()
        assert index.row(reader.id)["duration_s"] == 25
        assert index.row(reader.id)["last_step"] == 45
    finally:
        index.close()


def test_show_groups_artifacts_events_and_stop(store, capsys):
    reader = make_reader(store)
    reader.paths.artifact_manifest.parent.mkdir(parents=True, exist_ok=True)
    reader.paths.artifact_manifest.write_text(
        "".join(json_line({"kind": "image", "file": f"epoch-{i}.png"}) + "\n" for i in range(498))
    )
    reader.paths.events.write_text(
        "".join(json_line({"type": "checkpoint", "step": i, "t": 100}) + "\n" for i in range(14))
    )
    info = summarize(reader)
    info["stop_requested"] = "step"
    cli._show_text(reader, info)
    output = capsys.readouterr().out
    assert "image   498 files, latest epoch-497.png" in output
    assert "epoch-492.png" not in output
    assert "checkpoint ×14, steps 0–13" in output
    assert "stop pending step" in output
    info["state"] = "stopped"
    cli._show_text(reader, info)
    output = capsys.readouterr().out
    assert "stop pending" not in output
    assert "stopped on request (after a step)" in output
    info["state"] = "failed"
    cli._show_text(reader, info)
    assert "stop pending" not in capsys.readouterr().out


@pytest.mark.parametrize("given", ["analysis_spec.py:build", None])
@pytest.mark.parametrize("imported", [False, True])
def test_spec_resolution(store, tmp_path, monkeypatch, capsys, imported, given):
    """A spec is looked for where the run was started, except for an imported run. Without
    `--spec` it is the file named `analysis_spec.py`."""
    reader = make_reader(store)
    recorded = tmp_path / "recorded"
    recorded.mkdir()
    spec = recorded / "analysis_spec.py"
    spec.write_text("# test spec\n")
    atomic_write_json(reader.paths.launch_json, {"cwd": str(recorded), "imported": imported})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_resolve", lambda _: reader)
    calls = []
    monkeypatch.setattr(
        trace_cli.subprocess,
        "run",
        lambda argv, **kw: calls.append((argv, kw)) or SimpleNamespace(returncode=0),
    )
    args = Namespace(
        run=reader.id,
        spec=given,
        backend=None,
        env=None,
        checkpoint="best",
        what=None,
        option=None,
        check=False,
        json=False,
    )
    if imported:
        with pytest.raises(SystemExit) as error:
            trace_cli.cmd_analyze(args)
        assert str(recorded) not in str(error.value)
        assert ("Name one with --spec" in str(error.value)) == (given is None)
        assert not calls
    else:
        suffix = ":build" if given else ""
        assert trace_cli.cmd_analyze(args) == 0
        assert str(spec) + suffix in calls[-1][0]
        assert "--check" not in calls[-1][0]
        assert cli._tilde(str(spec)) in capsys.readouterr().err
        # With --check the runner is asked to check, and nothing is counted as recorded.
        args.check = args.json = True
        assert trace_cli.cmd_analyze(args) == 0
        assert calls[-1][0][-2:] == ["--check", "--json"]
        assert "result(s) recorded" not in capsys.readouterr().err
        args.check = args.json = False
        spec.unlink()
        with pytest.raises(SystemExit) as error:
            trace_cli.cmd_analyze(args)
        assert str(spec) in str(error.value)
        assert str(tmp_path / "analysis_spec.py") in str(error.value)
    local = tmp_path / "analysis_spec.py"
    local.write_text("# local takes precedence\n")
    assert trace_cli.cmd_analyze(args) == 0
    assert str(local) + (":build" if given else "") in calls[-1][0]


def test_linux_hardware_names_driver_and_fingerprint(tmp_path, monkeypatch):
    device = tmp_path / "class/drm/card0/device"
    device.mkdir(parents=True)
    (device / "vendor").write_text("0x1002")
    (device / "device").write_text("0x731f")
    (device / "mem_info_vram_total").write_text(str(8 * 1024**3))
    driver = tmp_path / "bus/pci/drivers/amdgpu"
    driver.mkdir(parents=True)
    try:
        (device / "driver").symlink_to(driver)
    except OSError:
        pytest.skip("symlinks are unavailable")
    pci = tmp_path / "pci.ids"
    pci.write_text("1002  AMD\n\t731f  Radeon RX 5700 XT\n\t\t1002 0001  Subsystem\n")
    monkeypatch.setattr(hardware.platform, "release", lambda: "7.0")
    info = hardware._linux_info(tmp_path, (tmp_path / "missing", pci))
    assert info["gpu"] == "AMD Radeon RX 5700 XT"
    assert info["gpu_pci_id"] == "0x1002:0x731f"
    assert info["gpu_driver"] == "amdgpu (kernel 7.0)"
    old = {**info, "gpu": info["gpu_pci_id"], "gpu_driver": "7.0", "os_family": "Linux"}
    old.pop("gpu_pci_id")
    old.pop("gpu_driver_fingerprint")
    info["os_family"] = "Linux"
    assert hardware.hardware_fingerprint(info) == hardware.hardware_fingerprint(old)
    (device / "product_name").write_text("Product name")
    version = tmp_path / "module/amdgpu/version"
    version.parent.mkdir(parents=True)
    version.write_text("1.2")
    named = hardware._linux_info(tmp_path, (pci,))
    assert named["gpu"] == "Product name"
    assert named["gpu_driver"] == "1.2"
    assert hardware.hardware_fingerprint({**named, "os_family": "Linux"}) == (
        hardware.hardware_fingerprint(old)
    )
    (device / "product_name").unlink()
    assert hardware._linux_info(tmp_path, ())["gpu"] == "0x1002:0x731f"


def test_linux_nvidia_card_is_described_by_nvml(tmp_path, monkeypatch):
    device = tmp_path / "class/drm/card0/device"
    device.mkdir(parents=True)
    (device / "vendor").write_text("0x10de")
    (device / "device").write_text("0x1eb8")
    driver = tmp_path / "bus/pci/drivers/nvidia"
    driver.mkdir(parents=True)
    try:
        (device / "driver").symlink_to(driver)
    except OSError:
        pytest.skip("symlinks are unavailable")
    version = tmp_path / "module/nvidia/version"
    version.parent.mkdir(parents=True)
    version.write_text("580.82.07")
    monkeypatch.setattr(hardware.platform, "release", lambda: "6.6")
    calls = []

    def nvidia():
        calls.append(1)
        return {"name": "Tesla T4", "vram_total_mb": 15360.0}

    info = hardware._linux_info(tmp_path, (), nvidia)
    assert info["gpu"] == "Tesla T4" and info["gpu_vram_mb"] == 15360.0
    assert info["gpu_pci_id"] == "0x10de:0x1eb8" and info["gpu_driver"] == "580.82.07"
    assert calls == [1]
    # Without NVML the card keeps its PCI ID, and its unknown memory is not 0 MB.
    bare = hardware._linux_info(tmp_path, (), lambda: {})
    assert bare["gpu"] == "0x10de:0x1eb8" and bare["gpu_vram_mb"] is None
    # The fingerprint does not depend on what NVML could say.
    for record in (info, bare):
        record["os_family"] = "Linux"
    assert hardware.hardware_fingerprint(info) == hardware.hardware_fingerprint(bare)


def test_api_run_header_has_live_progress(store, monkeypatch):
    pytest.importorskip("fastapi")
    from training_tracker.server.app import create_app

    reader = make_reader(store)
    reader.paths.scalars.parent.mkdir(exist_ok=True)
    reader.paths.scalars.write_text(json_line({"step": 7, "t": 110, "m": {"loss": 1}}) + "\n")
    monkeypatch.setattr("training_tracker.store.summary.time.time", lambda: 120)
    app = create_app()
    try:
        endpoint = next(
            route.endpoint for route in app.routes if route.path == "/api/runs/{run_id}"
        )
        row = endpoint(reader.id)["run"]
        assert row["last_step"] == 7
        assert row["duration_s"] == 20
    finally:
        app.state.indexer.close()
