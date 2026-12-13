"""Who holds a run, and a forced stop, with real processes on Linux.

These fixes were written on Windows and tested there with a faked `/proc`. Here every
process is a real one, in a temporary store, and `/proc` is the system's own.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import time
from contextlib import ExitStack
from pathlib import Path

import pytest

from training_tracker._util import atomic_write_json, pid_alive, request_supervisor_kill
from training_tracker.launcher import cli
from training_tracker.launcher.supervisor import LaunchRequest, RunStillRunning, launch
from training_tracker.store import RunReader
from training_tracker.store.reader import process_started, run_being_written, run_process_alive
from training_tracker.store.trash import move_to_trash

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc")


def until(check, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := check():
            return value
        time.sleep(0.02)
    raise AssertionError("timed out waiting for the process")


@pytest.fixture
def linux_store(store, tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", cli._sdk_path())
    monkeypatch.setenv("TT_AGENT", "0")
    monkeypatch.chdir(tmp_path)
    (Path(os.environ["TT_CONFIG_DIR"]) / "config.toml").write_text(
        "[capture]\ntelemetry = false\nhost_details = false\ngit_patch = false\n"
        "packages = false\nenv_vars = false\n",
        encoding="utf-8",
    )
    return store


@pytest.fixture
def sessions(linux_store, tmp_path):
    cleanup = ExitStack()

    def close(proc, directory):
        for name in ("release-script", "allow-finalise", "allow-exit"):
            (directory / name).touch()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            child_file = directory / "script-pid"
            if child_file.exists():
                child = int(child_file.read_text(encoding="utf-8"))
                if pid_alive(child):
                    os.kill(child, signal.SIGKILL)
                # Let the supervisor collect its script before ending the supervisor.
                until(lambda: not Path(f"/proc/{child}").exists())
            proc.kill()
        finally:
            proc.wait(timeout=30)

    def start(name, *, sdk=True, hold_finalisation=False):
        directory = tmp_path / name
        directory.mkdir()
        script = directory / "train.py"
        script.write_text(
            "import os, time\nfrom pathlib import Path\n"
            "Path('script-pid').write_text(str(os.getpid()), encoding='utf-8')\n"
            "if os.environ.get('TT_RESUME'):\n"
            "    Path('resumed').touch()\n"
            "    raise SystemExit(0)\n"
            + (
                "import training_tracker as tt\n"
                "run = tt.init(project='test', argv=[])\nrun.finish()\n"
                if sdk
                else ""
            )
            + "Path('ready').touch()\n"
            "deadline = time.monotonic() + 300\n"
            "while not Path('release-script').exists():\n"
            "    if time.monotonic() > deadline: raise RuntimeError('script timeout')\n"
            "    time.sleep(0.02)\n",
            encoding="utf-8",
        )
        driver = directory / "supervisor.py"
        driver.write_text(
            "import sys, time\nfrom pathlib import Path\n"
            "from training_tracker.launcher import supervisor as s\n"
            "def wait(name):\n"
            "    deadline = time.monotonic() + 300\n"
            "    while not Path(name).exists():\n"
            "        if time.monotonic() > deadline: raise RuntimeError('barrier timeout')\n"
            "        time.sleep(0.02)\n"
            + (
                "real = s._finalize_uninstrumented\n"
                "def finalise(*args, **kwargs):\n"
                "    Path('finalising').touch()\n"
                "    wait('allow-finalise')\n"
                "    real(*args, **kwargs)\n"
                "s._finalize_uninstrumented = finalise\n"
                if hold_finalisation
                else ""
            )
            + "result = s.launch(s.LaunchRequest(command=[sys.executable, 'train.py'], "
            f"project='test', backend='cpu', echo=False, run_id={name!r}))\n"
            "Path('released').touch()\n"
            + ("wait('allow-exit')\n" if hold_finalisation else "")
            + "raise SystemExit(1 if result.state == 'superseded' else 0)\n",
            encoding="utf-8",
        )
        proc = subprocess.Popen(
            [sys.executable, str(driver)],
            cwd=directory,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        cleanup.callback(close, proc, directory)
        until((directory / "ready").exists)
        reader = RunReader(linux_store / "runs" / name)
        until(lambda: reader.status().get("supervisor_pid") == proc.pid)
        assert proc.poll() is None
        return proc, directory, reader

    with cleanup:
        yield start


def record(home, name, status):
    reader = RunReader(home / "runs" / name)
    reader.paths.ensure()
    atomic_write_json(reader.paths.run_json, {"id": name, "project": "test", "name": name})
    atomic_write_json(reader.paths.status_json, status)
    return reader


def test_a_zombie_does_not_hold_a_run(linux_store):
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        until(lambda: os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG))
        stat = Path(f"/proc/{proc.pid}/stat").read_text(encoding="utf-8")
        assert stat.rsplit(")", 1)[1].split()[0] == "Z"
        os.kill(proc.pid, 0)  # Existence alone succeeds for this unreaped zombie.
        status = {
            "state": "finished",
            "supervisor_pid": proc.pid,
            "session_started_at": time.time(),
        }
        reader = record(linux_store, "zombie", status)
        assert process_started(proc.pid) is not None
        assert pid_alive(proc.pid) is False
        with pytest.raises(ProcessLookupError):
            request_supervisor_kill(proc.pid)
        assert run_process_alive(proc.pid, status) is False
        assert run_being_written(status) is False
        assert reader.state() == "finished"
        atomic_write_json(reader.paths.status_json, {**status, "state": "running"})
        assert reader.state() == "stale"
        atomic_write_json(reader.paths.status_json, status)
        moved = move_to_trash(reader.paths.root, home=linux_store)
        assert moved.is_dir() and not reader.paths.root.exists()
    finally:
        proc.wait(timeout=30)


def test_a_live_previous_supervisor_refuses_both_resume_paths(sessions):
    proc, directory, reader = sessions("previous")
    assert reader.state() == "finished"
    # Supply relaunch details so privacy settings cannot mask the ownership refusal.
    atomic_write_json(
        reader.paths.launch_json,
        {
            "command": [sys.executable, "-c", "raise AssertionError('must not start')"],
            "environment": {"kind": "current"},
        },
    )
    before = reader.paths.status_json.read_bytes()
    events = reader.paths.events.read_bytes()
    assert not reader.paths.stop_file.exists()
    with pytest.raises(SystemExit, match="still running"):
        cli.main(["resume", reader.id])
    with pytest.raises(RunStillRunning, match="still running"):
        launch(
            LaunchRequest(
                command=[sys.executable, "-c", "raise AssertionError('must not start')"],
                resume_dir=reader.paths.root,
                echo=False,
                backend="cpu",
            )
        )
    assert proc.poll() is None and run_being_written(reader.status())
    assert reader.paths.status_json.read_bytes() == before
    assert reader.paths.events.read_bytes() == events
    assert not reader.paths.stop_file.exists()
    (directory / "release-script").touch()
    assert proc.wait(timeout=30) == 0
    assert reader.status().get("supervisor_pid") is None
    assert run_being_written(reader.status()) is False


def test_an_older_supervisor_leaves_a_copied_live_supervisor_status_alone(sessions):
    old, directory, reader = sessions("old")
    newer, _, replacement = sessions("newer")
    replacement_status = replacement.status()
    assert replacement_status["supervisor_pid"] == newer.pid
    # Admission prevents a takeover, so copy the other live supervisor's status in.
    atomic_write_json(reader.paths.status_json, replacement_status)
    before = {
        path: path.read_bytes()
        for path in (reader.paths.status_json, reader.paths.run_json, reader.paths.events)
    }
    (directory / "release-script").touch()
    assert old.wait(timeout=30) == 1
    assert newer.poll() is None
    assert all(path.read_bytes() == contents for path, contents in before.items())


def test_a_killed_supervisor_leaves_its_pid_but_does_not_hold_the_run(sessions):
    killed, directory, reader = sessions("killed", sdk=False, hold_finalisation=True)
    (directory / "release-script").touch()
    until((directory / "finalising").exists)
    status = reader.status()
    # The script is already collected; killing its supervisor cannot orphan it.
    assert not Path(f"/proc/{status['pid']}").exists()
    assert run_being_written(status)
    before = reader.paths.status_json.read_bytes()
    killed.kill()
    assert killed.wait(timeout=30) == -signal.SIGKILL
    assert reader.paths.status_json.read_bytes() == before
    assert reader.status()["supervisor_pid"] == killed.pid
    assert run_being_written(status) is False
    other = subprocess.Popen([sys.executable, "-c", "import time\nwhile True: time.sleep(0.05)"])
    try:
        # Substitute a later live PID; older timestamps avoid waiting for PID reuse. A
        # supervisor is told by its own start, so that is moved back with the session's.
        old = time.time() - 60
        reused = {
            **status,
            "supervisor_pid": other.pid,
            "session_started_at": old,
            "supervisor_started_at": old,
        }
        atomic_write_json(reader.paths.status_json, reused)
        assert process_started(other.pid) > reused["session_started_at"] + 5
        assert run_process_alive(other.pid, reused) is False
        assert run_being_written(reader.status()) is False
        assert other.poll() is None
    finally:
        other.kill()
        other.wait(timeout=30)


def test_kill_process_tree_kills_a_surviving_group_member(linux_store, tmp_path):
    # Isolate adoption in a helper, rather than changing pytest's subreaper setting.
    script = tmp_path / "group.py"
    script.write_text(
        textwrap.dedent(
            """\
            import ctypes
            import os
            import signal
            import subprocess
            import sys
            import time
            from pathlib import Path
            from training_tracker import _util

            def until(check):
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    if result := check():
                        return result
                    time.sleep(0.02)
                raise AssertionError('process timeout')

            assert ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0
            def interrupted(signum, frame):
                raise SystemExit(1)
            signal.signal(signal.SIGTERM, interrupted)
            child_code = (
                "import os, signal, time\\nfrom pathlib import Path\\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\\n"
                "Path('member.tmp').write_text(str(os.getpid()), encoding='utf-8')\\n"
                "Path('member.tmp').replace('member')\\n"
                "while True: time.sleep(0.05)\\n"
            )
            leader_code = (
                "import subprocess, sys, time\\n"
                f"subprocess.Popen([sys.executable, '-c', {child_code!r}])\\n"
                "while True: time.sleep(0.05)\\n"
            )
            leader = subprocess.Popen(
                [sys.executable, '-c', leader_code], start_new_session=True
            )
            real_killpg = os.killpg
            escalated = []
            try:
                until(Path('member').exists)
                member = int(Path('member').read_text(encoding='utf-8'))
                def killpg(group, signum):
                    assert group == leader.pid and group != os.getpgrp()
                    if signum == signal.SIGKILL:
                        assert leader.returncode == -signal.SIGTERM
                        assert not Path(f'/proc/{leader.pid}').exists()
                        assert _util.pid_alive(member)
                        assert os.getpgid(member) == group
                        escalated.append(True)
                    return real_killpg(group, signum)
                os.killpg = killpg
                _util.kill_process_tree(leader, grace=0.35)
                assert escalated
                result = until(lambda: os.waitpid(member, os.WNOHANG)[1])
                assert os.waitstatus_to_exitcode(result) == -signal.SIGKILL
            finally:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                os.killpg = real_killpg
                try:
                    real_killpg(leader.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                leader.wait(timeout=30)
                def collected():
                    try:
                        while os.waitpid(-1, os.WNOHANG)[0]:
                            pass
                    except ChildProcessError:
                        return True
                    return False
                until(collected)
            """
        ),
        encoding="utf-8",
    )
    proc = subprocess.Popen([sys.executable, str(script)])
    try:
        assert proc.wait(timeout=30) == 0
    finally:
        # The helper's finally collects its entire group, including on assertion failure.
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=30)


def test_stop_kill_waits_for_the_supervisors_last_write(sessions):
    proc, directory, reader = sessions("stopping", sdk=False, hold_finalisation=True)
    atomic_write_json(
        reader.paths.launch_json,
        {
            "command": [sys.executable, "train.py"],
            "cwd": str(directory),
            "environment": {"kind": "current"},
        },
    )
    stopper = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys\nfrom pathlib import Path\n"
            "from training_tracker.launcher import cli\n"
            "real = cli.run_process_alive\n"
            "def alive(pid, status):\n"
            "    result = real(pid, status)\n"
            f"    if Path({str(directory / 'finalising')!r}).exists():\n"
            f"        Path({str(directory / 'stop-waiting')!r}).touch()\n"
            "    return result\n"
            "cli.run_process_alive = alive\n"
            "raise SystemExit(cli.main(sys.argv[1:]))\n",
            "stop",
            reader.id,
            "--kill",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        until((directory / "finalising").exists)
        assert pid_alive(proc.pid)
        assert not pid_alive(reader.status()["pid"])
        assert run_being_written(reader.status())
        assert reader.status()["supervisor_pid"] == proc.pid
        assert not reader.paths.run_json.exists()
        assert not reader.paths.provenance_json.exists()
        # Observe the stop loop checking ownership while finalisation is still held.
        until((directory / "stop-waiting").exists)
        assert stopper.poll() is None, "stop returned while finalisation was held"
        (directory / "allow-finalise").touch()
        assert stopper.wait(timeout=30) == 0
        state = reader.status()
        assert state["state"] == "stopped" and state["exit_code"] == -signal.SIGTERM
        assert state.get("supervisor_pid") is None
        assert pid_alive(proc.pid) and not run_being_written(state)
        assert reader.paths.run_json.is_file() and reader.paths.provenance_json.is_file()
        assert cli.main(["resume", reader.id, "--quiet"]) == 0
        assert (directory / "resumed").exists()
        assert cli.main(["rm", reader.id, "--yes"]) == 0
        assert not reader.paths.root.exists()
    finally:
        (directory / "allow-finalise").touch()
        if stopper.poll() is None:
            stopper.kill()
        stopper.wait(timeout=30)
