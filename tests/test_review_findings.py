"""Regression cases from the review, using fake records and isolated processes."""

import json
import os
import shutil
import subprocess
import sys

import pytest

from training_tracker._util import atomic_write_json
from training_tracker.launcher import agent_cli, cli, detach, supervisor
from training_tracker.store import RunPaths, RunReader
from training_tracker.store.diagnose import diagnose


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "store"
    monkeypatch.setenv("TT_HOME", str(root))
    monkeypatch.setenv("TT_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("TT_PROJECT_DIR", "")
    monkeypatch.delenv("TT_AGENT", raising=False)
    return root


def record(home, name="review", **status):
    paths = RunPaths(home / "runs" / name)
    paths.ensure()
    atomic_write_json(paths.run_json, {"id": name, "project": "test", "created": 1})
    atomic_write_json(paths.status_json, {"state": "finished", **status})
    return RunReader(paths.root)


def declaration(reader):
    atomic_write_json(
        reader.paths.declarations_json,
        {
            "schema": 1,
            "task": None,
            "primary": "val/loss",
            "metrics": {"val/loss": {"direction": "min", "split": "val"}},
        },
    )


@pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX symlinks")
@pytest.mark.parametrize("kind", ["directory", "file", "inside"])
def test_install_links_refused_before_any_write(home, tmp_path, monkeypatch, kind):
    source = tmp_path / "source" / "reapoch-read"
    (source / "reference").mkdir(parents=True)
    (source / "SKILL.md").write_text("skill", encoding="utf-8")
    (source / "reference" / "segmentation.md").write_text("reference", encoding="utf-8")
    monkeypatch.setattr(agent_cli, "skills_dir", lambda: source.parent)
    dest = tmp_path / "dest"
    target = dest / "reapoch-read"
    target.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    if kind == "directory":
        (target / "reference").symlink_to(outside, target_is_directory=True)
    elif kind == "inside":
        (dest / "real").mkdir()
        (target / "reference").symlink_to(dest / "real", target_is_directory=True)
    else:
        (target / "reference").mkdir()
        (outside / "file").write_text("original", encoding="utf-8")
        (target / "reference" / "segmentation.md").symlink_to(outside / "file")
    with pytest.raises(SystemExit):
        cli.main(["agent", "install", "--to", str(dest), "--force"])
    assert not (target / "SKILL.md").exists()
    assert not (outside / "segmentation.md").exists()
    if kind == "file":
        assert (outside / "file").read_text(encoding="utf-8") == "original"


@pytest.mark.parametrize("failure_point", ["callback", "status", "registration"])
def test_start_callback_failure_kills_child_and_records_failure(home, monkeypatch, failure_point):
    monkeypatch.setattr(supervisor, "_code_now", lambda: None)
    monkeypatch.setattr(supervisor, "_finalize_uninstrumented", lambda *args: None)
    children = []
    original = subprocess.Popen

    def popen(*args, **kwargs):
        proc = original(*args, **kwargs)
        children.append(proc)
        return proc

    monkeypatch.setattr(supervisor.subprocess, "Popen", popen)

    def fail():
        raise OSError("injected handshake failure")

    if failure_point == "status":
        write = supervisor.atomic_write_json
        failed = False

        def write_once(path, payload):
            nonlocal failed
            if children and not failed:
                failed = True
                fail()
            write(path, payload)

        monkeypatch.setattr(supervisor, "atomic_write_json", write_once)
    elif failure_point == "registration":
        monkeypatch.setattr(supervisor, "record_launch_child", lambda *args: fail())

    try:
        with pytest.raises(OSError, match="handshake"):
            supervisor.launch(
                supervisor.LaunchRequest(
                    command=[sys.executable, "-c", "import time; time.sleep(60)"],
                    run_id="callback",
                    echo=False,
                    on_started=fail,
                )
            )
        assert children and all(p.poll() is not None for p in children)
        status = RunReader(home / "runs" / "callback").status()
        assert status["state"] == "failed"
        assert status["failure"]["type"] == "OSError"
    finally:
        for proc in children:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


@pytest.mark.parametrize("state", ["finished", "failed", "stopped"])
def test_rm_refuses_a_live_supervisor_in_any_state(home, monkeypatch, state, capsys):
    # The script has ended and said so; its supervisor is still writing the last files.
    reader = record(home, state=state, supervisor_pid=123)
    monkeypatch.setattr("training_tracker.store.reader.pid_alive", lambda pid: pid == 123)
    monkeypatch.setattr("training_tracker.store.reader.process_started", lambda pid: None)
    assert cli.main(["rm", reader.id]) == 1
    assert reader.paths.root.exists()
    assert "still running" in capsys.readouterr().err


@pytest.mark.parametrize("state", ["finished", "failed", "stopped"])
def test_rm_takes_an_ended_run_whose_own_process_lives_on(home, monkeypatch, state):
    # A notebook finishes its run and stays open: the finished run must be removable.
    reader = record(home, state=state, pid=123)
    monkeypatch.setattr("training_tracker.store.reader.pid_alive", lambda pid: pid == 123)
    monkeypatch.setattr("training_tracker.store.reader.process_started", lambda pid: None)
    assert cli.main(["rm", reader.id]) == 0
    assert not reader.paths.root.exists()


def test_rm_refuses_a_run_that_has_not_ended_and_whose_process_lives(home, monkeypatch, capsys):
    reader = record(home, state="created", pid=123)
    monkeypatch.setattr("training_tracker.store.reader.pid_alive", lambda pid: pid == 123)
    monkeypatch.setattr("training_tracker.store.reader.process_started", lambda pid: None)
    assert cli.main(["rm", reader.id]) == 1
    assert reader.paths.root.exists()
    assert "still running" in capsys.readouterr().err


def test_two_process_declarations_merge(home, tmp_path):
    reader = record(home)
    script = tmp_path / "declare.py"
    script.write_text(
        """import os, sys, time
from pathlib import Path
from training_tracker.sdk.run import Run, _empty_declarations
from training_tracker.store import RunPaths
run = Run.__new__(Run)
run.paths = RunPaths(Path(sys.argv[1]))
run._owner_pid = os.getpid()
run._finished = False
run._declarations = _empty_declarations()
run.event = lambda *a, **k: None
ready = Path(sys.argv[2])
ready.write_text("ready", encoding="utf-8")
deadline = time.monotonic() + 10
while not Path(sys.argv[3]).exists():
    if time.monotonic() > deadline: raise RuntimeError("barrier timed out")
    time.sleep(0.01)
if sys.argv[4] == "metric": run.declare_metric("loss", "min", primary=True)
else: run.declare_task("classification")
""",
        encoding="utf-8",
    )
    ready = [tmp_path / "one", tmp_path / "two"]
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                str(script),
                str(reader.paths.root),
                str(ready[i]),
                str(ready[1 - i]),
                kind,
            ]
        )
        for i, kind in enumerate(("metric", "task"))
    ]
    try:
        for proc in procs:
            assert proc.wait(timeout=15) == 0
        raw = json.loads(reader.paths.declarations_json.read_text(encoding="utf-8"))
        assert raw["task"] == "classification"
        assert raw["primary"] == "loss"
        assert raw["metrics"]["loss"]["direction"] == "min"
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission modes")
@pytest.mark.parametrize("existing", [False, True])
def test_crash_log_private_with_permissive_umask(home, existing):
    crashes = home / "crashes"
    if existing:
        crashes.mkdir(parents=True)
        crashes.chmod(0o755)
    previous = os.umask(0)
    try:
        path = cli._write_crash_log(["show"], ValueError("fake failure"))
    finally:
        os.umask(previous)
    assert crashes.stat().st_mode & 0o777 == 0o700
    assert path.stat().st_mode & 0o777 == 0o600


def test_missing_validation_does_not_claim_no_evaluations(home):
    reader = record(home)
    declaration(reader)
    report = diagnose(reader)
    text = json.dumps(report["validation"])
    assert "there were no evaluations" not in text
    assert "No val or test metric was logged" in text


def test_nonfinite_best_check_count_agrees_with_unassessed(home):
    reader = record(home)
    declaration(reader)
    reader.paths.scalars.write_text(
        "".join(json.dumps({"step": i, "t": i, "m": {"val/loss": "NaN"}}) + "\n" for i in range(4)),
        encoding="utf-8",
    )
    report = diagnose(reader)
    skipped = {s["check"] for s in report["not_assessed"]}
    assert report["checks"]["ran"] == report["checks"]["total"] - len(skipped)


def test_unlogged_declaration_has_documented_keys(home, capsys):
    reader = record(home)
    declaration(reader)
    assert cli.main(["diagnose", reader.id, "--json"]) == 0
    metric = json.loads(capsys.readouterr().out)["declared"]["metrics"]["val/loss"]
    assert metric["declared_by"] == "declared"
    for key in ("first", "last", "best", "last_minus_best"):
        assert metric[key] is None
    assert metric["reason"] == "the metric was declared but never logged"
    assert "source" not in metric


@pytest.mark.parametrize("failure_point", ["directory", "store"])
def test_detach_setup_failure_removes_scratch(home, tmp_path, monkeypatch, failure_point):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(detach.tempfile, "mkdtemp", lambda **kwargs: str(scratch))

    def fail(path):
        raise OSError("injected full disk")

    monkeypatch.setattr(
        detach, "ensure_store" if failure_point == "store" else "private_mkdir", fail
    )
    with pytest.raises(OSError, match="full disk"):
        detach.spawn([], home / "runs" / "run")
    assert not scratch.exists()


def test_late_detach_report_does_not_recreate_scratch(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    handshake = scratch / "started.json"
    detach.report(handshake, {"run_id": "test"})
    shutil.rmtree(scratch)
    detach.report(handshake, {"error": "late failure"})
    assert not scratch.exists()


def test_energy_json_marks_overflow_in_recorded_samples(home, monkeypatch, capsys):
    reader = record(home)
    reader.paths.system.write_text(
        "".join(json.dumps({"t": t, "m": {"gpu/power_w": 1e308}}) + "\n" for t in (0, 2, 4)),
        encoding="utf-8",
    )
    assert cli.main(["energy", reader.id, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["nonfinite_fields"]


@pytest.mark.parametrize("option", ["--other-watts", "--price", "--intensity"])
def test_energy_refuses_entered_arithmetic_overflow(home, capsys, option):
    reader = record(home)
    reader.paths.system.write_text(
        "".join(json.dumps({"t": t, "m": {"gpu/power_w": 1e10}}) + "\n" for t in (0, 2, 4)),
        encoding="utf-8",
    )
    assert cli.main(["energy", reader.id, option, "1e308", "--json"]) != 0
    assert "too large" in capsys.readouterr().out


def test_demo_help_uses_training_defaults(home, capsys):
    from training_tracker.demo import DEFAULTS

    with pytest.raises(SystemExit) as stopped:
        cli.main(["demo", "-h"])
    assert stopped.value.code == 0
    assert f"lr ({DEFAULTS['lr']})" in capsys.readouterr().out


@pytest.mark.parametrize("as_json", [False, True])
def test_status_accepts_run_selection(home, capsys, as_json):
    first = record(home, "first")
    record(home, "second")
    third = record(home, "third")
    assert cli.main(["status", first.id, third.id, *(["--json"] if as_json else [])]) == 0
    out = capsys.readouterr().out
    if as_json:
        assert {r["id"] for r in json.loads(out)["runs"]} == {first.id, third.id}
    else:
        assert "first" in out and "third" in out and "second" not in out


def test_status_selection_not_found(home, capsys):
    assert cli.main(["status", "absent", "--json"]) == 3
    assert json.loads(capsys.readouterr().out)["error"]["kind"] == "not_found"


@pytest.mark.parametrize("command", ["status", "show", "diagnose"])
def test_dead_run_state_is_immediately_stale(home, monkeypatch, capsys, command):
    reader = record(home, state="running", pid=123)
    monkeypatch.setattr("training_tracker.store.reader.pid_alive", lambda pid: False)
    assert cli.main([command, *([] if command == "status" else [reader.id]), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    state = (
        result["runs"][0]["state"]
        if command == "status"
        else result["run"]["state"]
        if command == "show"
        else next(f["state"] for f in result["completion"]["facts"] if f["id"] == "state")
    )
    assert state == "stale"


def test_stop_dead_run_does_not_file_request(home, monkeypatch, capsys):
    reader = record(home, state="running", pid=123)
    monkeypatch.setattr("training_tracker.store.reader.pid_alive", lambda pid: False)
    cli.main(["stop", reader.id])
    assert not reader.paths.stop_file.exists()
    assert "process is gone" in capsys.readouterr().out
