"""Stop requests, cancellation, supervisor grace periods, and pivoted compare timings."""

import json
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

import training_tracker as tt
from training_tracker.launcher.cli import main
from training_tracker.launcher.supervisor import LaunchRequest, launch
from training_tracker.report.common import short_id
from training_tracker.sdk.run import NullRun
from training_tracker.store import RunReader, list_runs
from training_tracker.store.control import cancel_stop, read_stop, request_stop


def test_stop_cli_replaces_requests_and_reports_cancellation(store, capsys):
    run = tt.init(project="test", argv=[])
    path = run.paths.stop_file
    assert main(["stop", run.id, "--cancel"]) == 0
    assert "no stop request pending" in capsys.readouterr().out
    for flags, kind in [([], "step"), (["--at", "epoch"], "epoch"), ([], "step")]:
        assert main(["stop", run.id, *flags]) == 0
        assert json.loads(path.read_text()) == {"kind": kind}
        assert main(["show", run.id]) == 0
        assert f"stop pending {kind}" in capsys.readouterr().out
        assert main(["show", run.id, "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["run"]["stop_requested"] == kind
    assert main(["stop", run.id, "--cancel"]) == 0
    assert "stop request cancelled" in capsys.readouterr().out
    assert read_stop(path) is None


def test_stop_cli_rejects_a_kind_with_cancel(store):
    with pytest.raises(SystemExit):
        main(["stop", "example", "--at", "epoch", "--cancel"])


@pytest.mark.parametrize("content", ["", "\n", "broken", "[]", '{"kind":"unknown"}'])
def test_legacy_and_malformed_stop_files_mean_step(tmp_path, content):
    path = tmp_path / "stop"
    path.write_text(content)
    assert read_stop(path) == "step"


def test_replacing_a_request_never_exposes_an_empty_file(tmp_path, monkeypatch):
    import training_tracker.store.control as control

    path = tmp_path / "control" / "stop"
    request_stop(path, "epoch")
    original = control.atomic_write_json

    def write(target, obj):
        assert read_stop(target) == "epoch"
        original(target, obj)

    monkeypatch.setattr(control, "atomic_write_json", write)
    request_stop(path, "step")
    assert read_stop(path) == "step"
    assert cancel_stop(path)
    assert not cancel_stop(path)


def test_sdk_stop_modes_cancellation_events_and_null_run(store, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("training_tracker.sdk.run.time.monotonic", lambda: clock[0])

    run = tt.init(project="test", argv=[])
    assert run.stop_requested is None
    assert run.should_stop() is False
    assert run.should_stop(at="epoch") is False

    # Epoch request stays False at step boundaries, honours cancel before acting.
    request_stop(run.paths.stop_file, "epoch")
    clock[0] += 0.1
    assert run.should_stop() is False  # rate-limited within 0.5s
    clock[0] += 0.5
    assert run.should_stop() is False
    assert run.stop_requested == "epoch"
    clock[0] += 0.6
    assert run.should_stop() is False  # unchanged request is only recorded once
    cancel_stop(run.paths.stop_file)
    clock[0] += 0.6
    assert run.should_stop(at="epoch") is False
    assert run.stop_requested is None

    # Tightening epoch -> step emits updated kind, and acting locks out late cancels.
    request_stop(run.paths.stop_file, "epoch")
    clock[0] += 0.6
    assert run.should_stop() is False
    request_stop(run.paths.stop_file, "step")
    clock[0] += 0.6
    assert run.should_stop() is True
    assert run.stop_requested == "step"
    cancel_stop(run.paths.stop_file)
    clock[0] += 0.6
    assert run.should_stop() is True
    assert run.should_stop(at="epoch") is True
    run.finish()

    reader = RunReader(run.dir)
    assert reader.status()["state"] == "stopped"
    stop_events = [e for e in reader.events() if e["type"] in ("stop_requested", "stop_cancelled")]
    assert [(e["type"], e.get("kind")) for e in stop_events] == [
        ("stop_requested", "epoch"),
        ("stop_cancelled", None),
        ("stop_requested", "epoch"),
        ("stop_requested", "step"),
    ]

    # Cancelling after should_stop(at="epoch") returned True still finishes as stopped.
    acted_epoch = tt.init(project="test", argv=[])
    request_stop(acted_epoch.paths.stop_file, "epoch")
    clock[0] += 0.6
    assert acted_epoch.should_stop(at="epoch") is True
    cancel_stop(acted_epoch.paths.stop_file)
    clock[0] += 0.6
    assert acted_epoch.should_stop(at="epoch") is True
    acted_epoch.finish()
    assert RunReader(acted_epoch.dir).status()["state"] == "stopped"

    # Cancelling before acting lets the run finish normally.
    unacted = tt.init(project="test", argv=[])
    request_stop(unacted.paths.stop_file, "epoch")
    clock[0] += 0.6
    assert unacted.should_stop() is False
    cancel_stop(unacted.paths.stop_file)
    unacted.finish()
    assert RunReader(unacted.dir).status()["state"] == "finished"

    null = NullRun()
    assert null.stop_requested is None
    assert null.should_stop() is False
    assert null.should_stop(at="epoch") is False
    with pytest.raises(ValueError):
        null.should_stop(at="batch")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        unacted.should_stop(at="batch")  # type: ignore[arg-type]


def _write_script(tmp_path: Path, body: str) -> list[str]:
    path = tmp_path / "train.py"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return [sys.executable, str(path)]


def test_supervisor_epoch_stop_outlasts_step_grace_period(store, tmp_path):
    cmd = _write_script(
        tmp_path,
        """
        import time
        import training_tracker as tt
        run = tt.init(project="p")
        while not run.stop_requested:
            time.sleep(0.05)
        time.sleep(1.5)  # longer than stop_grace=0.8
        assert run.should_stop(at="epoch")
        run.finish()
        """,
    )

    def send_epoch() -> None:
        deadline = time.time() + 15
        while time.time() < deadline:
            runs = list_runs()
            if runs and runs[-1].status().get("state") == "running":
                request_stop(runs[-1].paths.stop_file, "epoch")
                return
            time.sleep(0.05)

    thread = threading.Thread(target=send_epoch, daemon=True)
    thread.start()
    result = launch(LaunchRequest(command=cmd, echo=False, telemetry_interval=0.5, stop_grace=0.8))
    thread.join(timeout=5)
    reader = RunReader(result.run_dir)
    assert result.state == "stopped" and result.exit_code == 0
    assert not reader.status().get("forced_stop")
    assert "stop_forced" not in [e["type"] for e in reader.events()]


def test_supervisor_starts_step_grace_when_epoch_is_tightened_to_step(store, tmp_path):
    cmd = _write_script(
        tmp_path,
        """
        import time
        import training_tracker as tt
        run = tt.init(project="p")
        while True:
            time.sleep(0.05)
        """,
    )
    was_running_past_grace = False

    def escalate() -> None:
        nonlocal was_running_past_grace
        deadline = time.time() + 15
        while time.time() < deadline:
            runs = list_runs()
            if runs and runs[-1].status().get("state") == "running":
                request_stop(runs[-1].paths.stop_file, "epoch")
                time.sleep(1.3)
                was_running_past_grace = runs[-1].status().get("state") == "running"
                request_stop(runs[-1].paths.stop_file, "step")
                return
            time.sleep(0.05)

    thread = threading.Thread(target=escalate, daemon=True)
    thread.start()
    result = launch(LaunchRequest(command=cmd, echo=False, telemetry_interval=0.5, stop_grace=0.8))
    thread.join(timeout=5)
    reader = RunReader(result.run_dir)
    assert was_running_past_grace is True
    assert result.state == "stopped"
    assert reader.status()["forced_stop"] is True
    assert "stop_forced" in [e["type"] for e in reader.events()]


def test_supervisor_ctrl_c_writes_step_request(store, tmp_path, monkeypatch):
    cmd = _write_script(
        tmp_path,
        """
        import time
        import training_tracker as tt
        run = tt.init(project="p")
        while not run.should_stop():
            time.sleep(0.05)
        run.finish()
        """,
    )
    orig_wait = subprocess.Popen.wait
    raised = False

    def fake_wait(self, timeout=None):
        nonlocal raised
        # Only the supervisor's own wait on the training process, in the main
        # thread, is interrupted. Any other process the launcher starts (git,
        # a hardware query, possibly from a worker thread) must wait normally:
        # a KeyboardInterrupt raised there would end the whole test session.
        supervising = timeout == 0.5 and threading.current_thread() is threading.main_thread()
        if supervising and not raised:
            raised = True
            raise KeyboardInterrupt
        return orig_wait(self, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", fake_wait)
    result = launch(LaunchRequest(command=cmd, echo=False, telemetry_interval=0.5, stop_grace=5.0))
    reader = RunReader(result.run_dir)
    assert result.state == "stopped" and result.exit_code == 0
    assert json.loads(reader.paths.stop_file.read_text(encoding="utf-8")) == {"kind": "step"}


def test_compare_timings_is_pivoted_and_fits_within_100_columns(store, capsys):
    backends = ["cpu", "cuda", "directml", "mps"]
    runs = []
    for backend in backends:
        run = tt.init(project="bench", name=f"run-{backend}", argv=[], timing_every=2)
        run.register_backend({"backend": backend, "framework": "pytorch"}, sync=lambda: None)
        for _ in run.timed(range(5)):
            with run.phase("transfer"):
                pass
            with run.phase("very_long_custom_forward_backward_phase"):
                pass
        run.finish()
        runs.append(run)

    capsys.readouterr()
    assert main(["compare", *[r.id for r in runs]]) == 0
    out = capsys.readouterr().out
    marker = "step time (ms):"
    assert marker in out
    timing_block = out.split(marker, 1)[1].strip().splitlines()
    # Skip the two prose header lines before the table itself.
    table_lines = timing_block[2:]
    assert all(len(line) <= 100 for line in table_lines)
    header = table_lines[0]
    assert header.startswith("phase ")
    for run, backend in zip(runs, backends, strict=True):
        assert f"{short_id(run.id)}/{backend}" in header
    assert table_lines[-1].startswith("unprofiled wall ")
