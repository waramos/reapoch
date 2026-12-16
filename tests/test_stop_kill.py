"""Explicit force stops against temporary stores and ordinary Python processes."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from training_tracker._util import (
    atomic_write_json,
    kill_pid_tree,
    own_process_group,
    pid_alive,
)
from training_tracker.launcher import cli
from training_tracker.launcher.read_cli import pending_stop_note
from training_tracker.store import RunReader
from training_tracker.store.control import request_stop


@pytest.fixture
def kill_store(tmp_path, monkeypatch):
    home = tmp_path / "store"
    monkeypatch.setenv("TT_HOME", str(home))
    monkeypatch.setenv("PYTHONPATH", cli._sdk_path())
    for key in ("TT_RUN_DIR", "TT_SUPERVISED", "TT_RESUME", "TT_RESUME_FROM"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    (home / "cache").mkdir(parents=True)
    atomic_write_json(home / "cache" / "hardware.json", {"_cached_at": time.time(), "cpu": "fake"})
    (Path(os.environ["TT_CONFIG_DIR"]) / "config.toml").write_text(
        "[capture]\ntelemetry = false\nhost_details = false\ngit_patch = false\npackages = false\n",
        encoding="utf-8",
    )
    return home


def until(check, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := check():
            return value
        time.sleep(0.05)
    raise AssertionError("timed out waiting for the process")


def running(pid):
    # The sandbox's init may leave an exited orphan as a zombie.
    if sys.platform.startswith("linux"):
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            if stat.rsplit(")", 1)[1].split()[0] == "Z":
                return False
        except FileNotFoundError:
            return False
    return pid_alive(pid)


@pytest.mark.parametrize("mode", ["supervised", "detached", "sdk", "orphan", "plain"])
def test_kill_ignoring_run_and_child(kill_store, tmp_path, capsys, mode):
    ready = tmp_path / "ready.json"
    script = tmp_path / "train.py"
    init = (
        "import training_tracker as tt\nrun = tt.init(project='test', argv=[])\nrun_id = run.id\n"
        if mode != "plain"
        else "run_id = Path(os.environ['TT_RUN_DIR']).name\n"
    )
    script.write_text(
        "import json, os, subprocess, sys, time\nfrom pathlib import Path\n"
        + init
        + "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        + "Path('ready.json').write_text(json.dumps({'id': run_id, 'pid': os.getpid(), "
        "'child': child.pid}), encoding='utf-8')\n"
        "while True: time.sleep(0.05)\n",
        encoding="utf-8",
    )
    proc = None
    pids = []
    supervisor_pid = None
    try:
        if mode == "detached":
            assert (
                cli.main(
                    ["run", "--detach", "--project", "test", "--", sys.executable, str(script)]
                )
                == 0
            )
            root = next((kill_store / "runs").iterdir())
            supervisor_pid = RunReader(root).status().get("supervisor_pid")
        else:
            command = [sys.executable, str(script)]
            if mode != "sdk":
                command = [
                    sys.executable,
                    "-m",
                    "training_tracker.launcher.cli",
                    "run",
                    "--quiet",
                    "--project",
                    "test",
                    "--",
                    *command,
                ]
            proc = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                **({} if mode == "sdk" else own_process_group()),
            )
        until(ready.exists)
        data = json.loads(ready.read_text(encoding="utf-8"))
        pids = [data["pid"], data["child"]]
        reader = RunReader(kill_store / "runs" / data["id"])
        until(lambda: reader.status().get("pid") == data["pid"])
        supervisor_pid = reader.status().get("supervisor_pid")
        if mode == "orphan":
            proc.kill()
            if sys.platform.startswith("linux"):
                until(lambda: not running(proc.pid))
            else:
                proc.wait(timeout=10)
        assert cli.main(["stop", reader.id]) == 0
        assert all(running(pid) for pid in pids)
        capsys.readouterr()
        assert cli.main(["stop", reader.id, "--kill"]) == 0
        assert f"{reader.id} stopped" in capsys.readouterr().out
        if proc is not None:
            # Where the test started the script itself, it is the script's parent: until it
            # collects the script, the script's id still answers on macOS, where an ended
            # process cannot be told from a live one. Elsewhere this waits for the launcher.
            proc.wait(timeout=15)
        until(lambda: all(not running(pid) for pid in pids))
        assert reader.status()["state"] == "stopped"
        assert reader.status()["forced_stop"] is True
        assert reader.status().get("failure") is None
        assert reader.status()["ended_at"]
        assert cli.main(["stop", reader.id, "--kill"]) == 0
        assert "already ended (stopped)" in capsys.readouterr().out
    finally:
        if not pids and ready.exists():
            data = json.loads(ready.read_text(encoding="utf-8"))
            pids = [data["pid"], data["child"]]
        for pid in reversed(pids):
            if running(pid):
                kill_pid_tree(pid)
        if proc is not None:
            if proc.poll() is None:
                kill_pid_tree(proc.pid)
            proc.wait(timeout=10)
        elif supervisor_pid and running(supervisor_pid):
            kill_pid_tree(supervisor_pid)


def record(home, **status):
    reader = RunReader(home / "runs" / "test-run")
    reader.paths.ensure()
    atomic_write_json(reader.paths.run_json, {"id": reader.id, "name": "test", "project": "test"})
    atomic_write_json(reader.paths.status_json, status)
    return reader


@pytest.mark.parametrize("key", ["pid", "supervisor_pid"])
def test_kill_refuses_reused_pid(kill_store, monkeypatch, capsys, key):
    reader = record(kill_store, state="running", started_at=1, **{key: 12345})
    monkeypatch.setattr(cli, "pid_alive", lambda pid: pid == 12345)
    monkeypatch.setattr("training_tracker.store.reader.pid_alive", lambda pid: pid == 12345)
    monkeypatch.setattr("training_tracker.store.reader.process_started", lambda pid: 100)
    monkeypatch.setattr(cli, "kill_pid_tree", lambda pid: pytest.fail("signalled a reused PID"))
    monkeypatch.setattr(
        cli, "request_supervisor_kill", lambda pid: pytest.fail("signalled a reused PID")
    )
    assert cli.main(["stop", reader.id, "--kill"]) == 1
    assert "belongs to another process" in capsys.readouterr().err
    assert not reader.paths.stop_file.exists()
    assert reader.status()["state"] == "running"


@pytest.mark.parametrize("state", ["finished", "failed", "stopped"])
def test_kill_already_ended(kill_store, capsys, state):
    reader = record(kill_store, state=state)
    assert cli.main(["stop", reader.id, "--kill"]) == 0
    assert f"already ended ({state})" in capsys.readouterr().out
    assert not reader.paths.stop_file.exists()


@pytest.mark.parametrize(
    "kind,age,alive,state,expected",
    [
        ("step", 61, True, "running", True),
        ("step", 59, True, "running", False),
        ("epoch", 61, True, "running", False),
        ("step", 61, False, "running", False),
        ("step", 61, True, "stopped", False),
    ],
)
def test_pending_stop_note(kill_store, monkeypatch, capsys, kind, age, alive, state, expected):
    reader = record(kill_store, state=state, started_at=time.time(), pid=12345)
    monkeypatch.setattr("training_tracker.launcher.read_cli.process_alive", lambda status: alive)
    request_stop(reader.paths.stop_file, kind)
    stamp = time.time() - age
    os.utime(reader.paths.stop_file, (stamp, stamp))
    hint = f"tt stop {reader.id} --kill"
    assert (pending_stop_note(reader) is not None) is expected
    for command in ("show", "status"):
        assert cli.main([command, reader.id] if command == "show" else [command]) == 0
        assert (hint in capsys.readouterr().out) is expected


def test_kill_options_are_exclusive(kill_store):
    for flags in (["--cancel"], ["--at", "epoch"]):
        with pytest.raises(SystemExit):
            cli.main(["stop", "test-run", "--kill", *flags])


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="start-time reader needs Linux /proc"
)
def test_kill_leaves_another_live_process_untouched(kill_store, capsys):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        reader = record(kill_store, state="running", pid=proc.pid, started_at=time.time() - 100)
        assert cli.main(["stop", reader.id, "--kill"]) == 1
        assert "belongs to another process" in capsys.readouterr().err
        assert proc.poll() is None
    finally:
        proc.kill()
        proc.wait(timeout=10)


def test_kill_refuses_remote_record(kill_store, monkeypatch, capsys):
    reader = record(kill_store, state="running", pid=12345, host="other-host")
    monkeypatch.setattr("socket.gethostname", lambda: "local-host")
    monkeypatch.setattr(cli, "kill_pid_tree", lambda pid: pytest.fail("signalled a remote PID"))
    assert cli.main(["stop", reader.id, "--kill"]) == 1
    assert "another host" in capsys.readouterr().err
    assert not reader.paths.stop_file.exists()


def test_failed_direct_kill_does_not_finalise_record(kill_store, monkeypatch):
    reader = record(kill_store, state="running", pid=12345)
    monkeypatch.setattr(cli, "pid_alive", lambda pid: pid == 12345)
    monkeypatch.setattr(cli, "run_process_alive", lambda pid, status: pid == 12345)

    def denied(pid):
        raise PermissionError("denied")

    monkeypatch.setattr(cli, "kill_pid_tree", denied)
    assert cli.main(["stop", reader.id, "--kill"]) != 0
    assert reader.status()["state"] == "running"


@pytest.mark.parametrize("create", [False, True])
def test_windows_kill_notification_handles_are_closed(monkeypatch, create):
    import ctypes
    from types import SimpleNamespace

    from training_tracker import _util

    calls = []

    def function(name, result):
        def call(*args):
            calls.append((name, args))
            return result

        return call

    kernel = SimpleNamespace(
        **{
            name: function(name, 123 if name in ("CreateEventW", "OpenEventW") else 1)
            for name in (
                "CreateEventW",
                "OpenEventW",
                "SetEvent",
                "WaitForSingleObject",
                "CloseHandle",
            )
        }
    )
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **kw: kernel, raising=False)
    monkeypatch.setattr(_util, "sys", SimpleNamespace(platform="win32"))
    if create:
        with _util.windows_kill_event(42, create=True) as (api, handle):
            assert api is kernel and handle == 123
        assert calls[0] == ("CreateEventW", (None, False, False, "Local\\reapoch-kill-42"))
    else:
        _util.request_supervisor_kill(42)
        assert calls[0] == ("OpenEventW", (2, False, "Local\\reapoch-kill-42"))
        assert calls[1] == ("SetEvent", (123,))
    assert calls[-1] == ("CloseHandle", (123,))


def test_windows_direct_kill_uses_taskkill_tree(monkeypatch):
    from types import SimpleNamespace

    from training_tracker import _util

    monkeypatch.setattr(_util, "sys", SimpleNamespace(platform="win32"))
    calls = []

    def taskkill(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(_util.subprocess, "run", taskkill)
    monkeypatch.setattr(_util, "pid_alive", lambda pid: False)
    _util.kill_pid_tree(42)
    assert calls == [[_util._taskkill(), "/PID", "42", "/T", "/F"]]


def _fake_processes(monkeypatch, alive):
    killed = []
    monkeypatch.setattr(cli, "pid_alive", lambda pid: pid in alive)
    monkeypatch.setattr(cli, "run_process_alive", lambda pid, status: pid in alive)

    def kill(pid):
        killed.append(pid)
        alive.discard(pid)

    monkeypatch.setattr(cli, "kill_pid_tree", kill)
    return killed


def test_kill_ends_a_child_that_started_while_its_supervisor_was_dying(kill_store, monkeypatch):
    reader = record(kill_store, state="running", supervisor_pid=111)
    alive = {111}
    killed = _fake_processes(monkeypatch, alive)

    def asked(pid):
        # The child records its id, and the supervisor dies without ending it.
        atomic_write_json(reader.paths.status_json, {**reader.status(), "pid": 222})
        alive.discard(111)
        alive.add(222)

    monkeypatch.setattr(cli, "request_supervisor_kill", asked)
    assert cli.main(["stop", reader.id, "--kill"]) == 0
    assert killed == [222]
    assert reader.status()["state"] == "stopped"


def test_kill_goes_on_when_the_supervisors_event_is_gone(kill_store, monkeypatch):
    reader = record(kill_store, state="running", supervisor_pid=111, pid=222)
    alive = {111, 222}
    killed = _fake_processes(monkeypatch, alive)

    def gone(pid):
        alive.discard(111)
        raise FileNotFoundError(2, "no such event")

    monkeypatch.setattr(cli, "request_supervisor_kill", gone)
    assert cli.main(["stop", reader.id, "--kill"]) == 0
    assert killed == [222]
    assert reader.status()["state"] == "stopped"


def test_kill_refuses_a_record_that_became_another_hosts_while_it_waited(kill_store, monkeypatch):
    reader = record(kill_store, state="running", supervisor_pid=111)
    alive = {111}
    killed = _fake_processes(monkeypatch, alive)
    monkeypatch.setattr("socket.gethostname", lambda: "local-host")

    def asked(pid):
        # Another machine takes the run on a shared store; its child's id is in use here.
        atomic_write_json(
            reader.paths.status_json, {**reader.status(), "pid": 222, "host": "other-host"}
        )
        alive.discard(111)
        alive.add(222)

    monkeypatch.setattr(cli, "request_supervisor_kill", asked)
    assert cli.main(["stop", reader.id, "--kill"]) == 1
    assert killed == [] and reader.status()["state"] == "running"


def test_kill_does_not_mark_a_run_stopped_that_was_resumed_while_it_waited(kill_store, monkeypatch):
    reader = record(kill_store, state="running", supervisor_pid=111, pid=222)
    alive = {111, 222}
    killed = _fake_processes(monkeypatch, alive)

    def asked(pid):
        # The session ends, and a resume claims the run before its child has an id.
        alive.difference_update({111, 222})
        alive.add(333)
        atomic_write_json(
            reader.paths.status_json,
            {**reader.status(), "state": "created", "pid": None, "supervisor_pid": 333},
        )

    monkeypatch.setattr(cli, "request_supervisor_kill", asked)
    assert cli.main(["stop", reader.id, "--kill"]) == 1
    assert killed == []
    status = reader.status()
    assert status["state"] == "created" and "forced_stop" not in status
    # Asked again, it is the new session that is ended.
    monkeypatch.setattr(cli, "request_supervisor_kill", lambda pid: alive.discard(333))
    assert cli.main(["stop", reader.id, "--kill"]) == 0
    assert reader.status()["state"] == "stopped"


def _identities(monkeypatch, alive, own):
    """Processes that exist (`alive`) and those of them that are the run's own (`own`)."""
    killed, asked = [], []
    monkeypatch.setattr(cli, "pid_alive", lambda pid: pid in alive)
    monkeypatch.setattr(cli, "run_process_alive", lambda pid, status: pid in alive and pid in own)

    def kill(pid):
        killed.append(pid)
        alive.discard(pid)

    monkeypatch.setattr(cli, "kill_pid_tree", kill)
    return killed, asked


def test_kill_ends_the_runs_child_beside_a_supervisor_id_given_to_another(kill_store, monkeypatch):
    reader = record(kill_store, state="running", supervisor_pid=111, pid=222)
    killed, asked = _identities(monkeypatch, {111, 222}, own={222})
    monkeypatch.setattr(cli, "request_supervisor_kill", asked.append)
    assert cli.main(["stop", reader.id, "--kill"]) == 0
    assert killed == [222] and asked == []
    assert reader.status()["state"] == "stopped"


def test_kill_asks_the_runs_supervisor_beside_a_child_id_given_to_another(kill_store, monkeypatch):
    reader = record(kill_store, state="running", supervisor_pid=111, pid=222)
    alive = {111, 222}
    killed, asked = _identities(monkeypatch, alive, own={111})

    def ask(pid):
        asked.append(pid)
        alive.discard(111)

    monkeypatch.setattr(cli, "request_supervisor_kill", ask)
    assert cli.main(["stop", reader.id, "--kill"]) == 0
    assert asked == [111] and killed == []


def test_kill_leaves_a_session_started_without_the_launcher_while_it_waited(
    kill_store, monkeypatch
):
    reader = record(
        kill_store, state="running", supervisor_pid=111, pid=222, session_started_at=10.0
    )
    alive = {111, 222}
    killed = _fake_processes(monkeypatch, alive)

    def asked(pid):
        # The session ends, and a script resumes the run by itself: no supervisor.
        alive.difference_update({111, 222})
        alive.add(333)
        atomic_write_json(
            reader.paths.status_json,
            {
                **reader.status(),
                "state": "running",
                "pid": 333,
                "supervisor_pid": None,
                "session_started_at": 20.0,
            },
        )

    monkeypatch.setattr(cli, "request_supervisor_kill", asked)
    assert cli.main(["stop", reader.id, "--kill"]) == 1
    assert killed == [] and reader.status()["state"] == "running"


def test_kill_ends_a_child_that_records_its_id_after_the_first_look(kill_store, monkeypatch):
    reader = record(kill_store, state="running", supervisor_pid=111)
    alive = {111}
    killed = _fake_processes(monkeypatch, alive)
    monkeypatch.setattr(cli, "request_supervisor_kill", lambda pid: alive.discard(111))
    real = cli.atomic_write_json

    def write(path, record):
        real(path, record)
        if record.get("state") == "stopped" and 222 not in alive and not killed:
            # The child the dead supervisor had started reaches the SDK only now, after
            # the last reading before the write.
            alive.add(222)
            real(path, {**record, "pid": 222})

    monkeypatch.setattr(cli, "atomic_write_json", write)
    assert cli.main(["stop", reader.id, "--kill"]) == 0
    assert reader.status()["state"] == "stopped"
    assert killed == [222]


def test_kill_does_not_ask_the_supervisor_again_once_the_run_has_ended(kill_store, monkeypatch):
    reader = record(kill_store, state="running", supervisor_pid=111, pid=222)
    alive = {111, 222}
    killed = _fake_processes(monkeypatch, alive)
    asked = []

    def ask(pid):
        asked.append(pid)
        # The script records its end and hangs as it closes; the supervisor, a queue
        # worker, is still there and would hand a second signal to its next job.
        atomic_write_json(reader.paths.status_json, {**reader.status(), "state": "finished"})

    real_kill = cli.kill_pid_tree

    def kill(pid):
        real_kill(pid)
        alive.discard(111)

    monkeypatch.setattr(cli, "kill_pid_tree", kill)
    monkeypatch.setattr(cli, "request_supervisor_kill", ask)
    assert cli.main(["stop", reader.id, "--kill"]) == 0
    assert asked == [111] and killed == [222]


def test_a_supervisor_is_told_by_its_own_start_not_the_scripts(monkeypatch):
    from training_tracker.store import reader as store_reader

    monkeypatch.setattr(store_reader, "pid_alive", lambda pid: True)
    # A program given the dead supervisor's id after it, and before the script reached the SDK.
    monkeypatch.setattr(store_reader, "process_started", lambda pid: 150.0)
    status = {
        "pid": 222,
        "supervisor_pid": 111,
        "started_at": 100.0,
        "supervisor_started_at": 100.0,
        "session_started_at": 200.0,
    }
    assert store_reader.run_process_alive(111, status) is False
    assert store_reader.run_process_alive(222, status) is True
    # A record written before the field existed is read as it was.
    del status["supervisor_started_at"]
    assert store_reader.run_process_alive(111, status) is True


def test_kill_leaves_a_run_that_recorded_its_end_while_it_waited(kill_store, monkeypatch, capsys):
    reader = record(kill_store, state="running", supervisor_pid=111, pid=222)
    alive = {111, 222}
    killed = _fake_processes(monkeypatch, alive)
    before = reader.status()

    def asked(pid):
        # The supervisor dies; the script finishes by itself and is still closing.
        atomic_write_json(reader.paths.status_json, {**before, "state": "finished"})
        alive.discard(111)

    monkeypatch.setattr(cli, "request_supervisor_kill", asked)
    seen = iter([{**before}, {**before}])
    real = type(reader).status

    def status(self):
        # The first reading and the loop's are the old one; the one after is the record.
        return next(seen, None) or real(self)

    monkeypatch.setattr(type(reader), "status", status)
    assert cli.main(["stop", reader.id, "--kill"]) == 0
    assert killed == []
    # Ended and another machine's by then: still ended, as on a first reading.
    atomic_write_json(reader.paths.status_json, {**before, "state": "running"})
    alive.add(111)
    seen = iter([{**before}, {**before}])
    monkeypatch.setattr("socket.gethostname", lambda: "local-host")
    monkeypatch.setattr(
        cli,
        "request_supervisor_kill",
        lambda pid: (
            atomic_write_json(
                reader.paths.status_json, {**before, "state": "finished", "host": "other-host"}
            ),
            alive.discard(111),
        ),
    )
    assert cli.main(["stop", reader.id, "--kill"]) == 0
    assert killed == []
