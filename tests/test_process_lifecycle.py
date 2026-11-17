"""Regression tests for launcher process ownership and environment isolation."""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from training_tracker._util import kill_process_tree, own_process_group
from training_tracker.launcher import cli, envspec, supervisor

POSIX = pytest.mark.skipif(
    sys.platform == "win32", reason="Requires POSIX process groups and signals"
)


def wait_for(predicate, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("Timed out waiting for child process")


def running(pid):
    # Orphans may remain zombies until the sandbox's init reaps them.
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists() and stat.read_text(encoding="utf-8").split(") ", 1)[1].startswith("Z"):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.fixture
def private_home(tmp_path, monkeypatch):
    home = tmp_path / "store"
    monkeypatch.setenv("TT_HOME", str(home))
    (home / "cache").mkdir(parents=True)
    (home / "cache" / "hardware.json").write_text(
        json.dumps({"_cached_at": time.time(), "cpu": "test CPU"}), encoding="utf-8"
    )
    config = Path(os.environ["TT_CONFIG_DIR"])
    (config / "config.toml").write_text(
        "[capture]\ntelemetry = false\nhost_details = false\ngit_patch = false\npackages = false\n",
        encoding="utf-8",
    )
    return home


@pytest.mark.parametrize("mode", ["system", "venv", "conda"])
def test_clean_env_uses_environment_boundaries(tmp_path, monkeypatch, mode):
    prefix = tmp_path / "venv"
    prefix.mkdir()
    if mode == "conda":
        (prefix / "conda-meta").mkdir()
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(
        sys, "base_prefix", str(tmp_path / "base") if mode == "venv" else str(prefix)
    )
    inside = str(prefix / "bin")
    sibling = str(tmp_path / "venv2" / "bin")
    data = str(tmp_path / "venv-data" / "x")
    env = {
        "PATH": os.pathsep.join([inside, sibling]),
        "DATA": data,
        "CERT": str(prefix / "ssl"),
        "LIBS": os.pathsep.join([inside, sibling]),
        "PIXI_TEST": "yes",
        "CONDA_TEST": "yes",
        "VIRTUAL_ENV": "yes",
        "PYTHONHOME": "yes",
    }
    cleaned = envspec._clean_env(env)
    assert cleaned["DATA"] == data
    assert cleaned["PATH"] == (env["PATH"] if mode == "system" else sibling)
    assert cleaned["LIBS"] == (env["LIBS"] if mode == "system" else sibling)
    assert ("CERT" in cleaned) == (mode == "system")
    assert not set(cleaned) & {"PIXI_TEST", "CONDA_TEST", "VIRTUAL_ENV", "PYTHONHOME"}


@POSIX
def test_system_usr_prefix_preserves_system_paths(monkeypatch):
    monkeypatch.setattr(sys, "prefix", "/usr")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    monkeypatch.setattr(Path, "is_dir", lambda self: False)
    env = {
        "PATH": "/usr/bin:/usr/local/bin",
        "LD_LIBRARY_PATH": "/usr/lib64-nvidia",
        "CUDA_HOME": "/usr/local/cuda",
        "SHELL": "/usr/bin/bash",
        "SSL_CERT_FILE": "/usr/share/cert.pem",
        "XDG_DATA_DIRS": "/usr/share:/opt/share",
    }
    assert envspec._clean_env(env) == env


@pytest.mark.parametrize("kind", ["python", "venv", "pixi"])
def test_absolute_current_interpreter_is_replaced(tmp_path, kind):
    interpreter = envspec.venv_python(str(tmp_path)) if kind == "venv" else tmp_path / "python3.14"
    interpreter.parent.mkdir(parents=True, exist_ok=True)
    interpreter.touch()
    spec = envspec.EnvSpec(
        kind, path=str(tmp_path) if kind == "venv" else str(interpreter), name="target"
    )
    argv, _ = envspec.build(spec, [sys.executable, "-c", "pass"], {"PATH": ""})
    assert argv == (
        ["pixi", "run", "-e", "target", "python", "-c", "pass"]
        if kind == "pixi"
        else [str(interpreter), "-c", "pass"]
    )


def test_smoke_uses_current_interpreter_without_python_on_path(private_home, monkeypatch):
    monkeypatch.setenv("PATH", "")
    seen = []

    class FakeProcess:
        returncode = 0

        def __init__(self, argv, **kwargs):
            seen.append(argv)

        def communicate(self, timeout=None):
            return '{"ok": true}', ""

    monkeypatch.setattr(cli.subprocess, "Popen", FakeProcess)
    assert cli._smoke("cpu", envspec.EnvSpec("current"), False)["ok"]
    assert seen[0][0] == sys.executable


def test_probe_uses_current_interpreter(monkeypatch):
    from training_tracker.envs import checker

    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(envspec, "from_config", lambda *args: envspec.EnvSpec("current"))
    assert checker._command({})[0][0] == sys.executable


@POSIX
@pytest.mark.parametrize("leader_exits", [True, False])
def test_tree_cleanup_includes_term_ignoring_grandchild(tmp_path, leader_exits):
    pidfile = tmp_path / "pid"
    child = (
        "import os,signal,time,pathlib; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
        f"pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid()),encoding='utf-8'); "
        "time.sleep(90)"
    )
    parent = f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',{child!r}]); "
    parent += "time.sleep(1)" if leader_exits else "time.sleep(90)"
    proc = subprocess.Popen([sys.executable, "-c", parent], **own_process_group())
    pid = None
    try:
        wait_for(pidfile.exists)
        pid = int(pidfile.read_text(encoding="utf-8"))
        if leader_exits:
            proc.wait(timeout=5)
        kill_process_tree(proc)
        wait_for(lambda: not running(pid))
        assert proc.poll() is not None
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


@POSIX
def test_smoke_timeout_cleans_grandchild(private_home, tmp_path, monkeypatch):
    pidfile = tmp_path / "pid"
    child = (
        "import os,time,pathlib; "
        f"pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid()),encoding='utf-8'); "
        "time.sleep(90)"
    )
    parent = (
        f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',{child!r}]); "
        "time.sleep(90)"
    )
    monkeypatch.setattr(
        envspec, "build", lambda spec, command, env: ([sys.executable, "-c", parent], env)
    )
    pid = None
    try:
        result = cli._smoke("cpu", envspec.EnvSpec("current"), False, timeout=1)
        assert result["ok"] is False
        assert "timed out after 1 s" in result["error"]
        pid = int(pidfile.read_text(encoding="utf-8"))
        wait_for(lambda: not running(pid))
    finally:
        if pid is None and pidfile.exists():
            pid = int(pidfile.read_text(encoding="utf-8"))
        if pid and running(pid):
            os.kill(pid, signal.SIGKILL)


@POSIX
@pytest.mark.parametrize("signum", [signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)])
@pytest.mark.parametrize("mode", ["cooperative", "second_signal", "grace"])
def test_supervisor_signal_stops_instrumented_run(private_home, tmp_path, signum, mode):
    script = tmp_path / "train.py"
    ready = tmp_path / "ready"
    script.write_text(
        "import os,time,pathlib\nimport training_tracker as tt\n"
        "run = tt.init(project='test')\n"
        f"pathlib.Path({str(ready)!r}).write_text(str(os.getpid()),encoding='utf-8')\n"
        "while not run.should_stop():\n    run.log({'step':1})\n"
        "    print('step',flush=True)\n    time.sleep(0.05)\n"
        "run.finish()\n",
        encoding="utf-8",
    )
    if mode != "cooperative":
        script.write_text(
            script.read_text(encoding="utf-8").replace(
                "while not run.should_stop():", "while True:"
            ),
            encoding="utf-8",
        )
    command = [
        sys.executable,
        "-m",
        "training_tracker.launcher.cli",
        "run",
        "--",
        sys.executable,
        str(script),
    ]
    if mode == "grace":
        command = [
            sys.executable,
            "-c",
            "from training_tracker.launcher.supervisor import LaunchRequest, launch; "
            f"launch(LaunchRequest(command={[sys.executable, str(script)]!r}, stop_grace=0.2))",
        ]
    proc = subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        **own_process_group(),
    )
    pid = None
    try:
        wait_for(ready.exists)
        pid = int(ready.read_text(encoding="utf-8"))
        os.kill(proc.pid, signum)
        if mode == "second_signal":
            wait_for(lambda: list((private_home / "runs").glob("*/control/stop")))
            os.kill(proc.pid, signal.SIGHUP if signum == signal.SIGTERM else signal.SIGTERM)
        started = time.monotonic()
        _, stderr = proc.communicate(timeout=20)
        assert proc.returncode == 0, stderr.decode()
        wait_for(lambda: not running(pid))
        statusfile = next((private_home / "runs").glob("*/status.json"))
        status = json.loads(statusfile.read_text(encoding="utf-8"))
        assert status["state"] == "stopped"
        assert not status.get("failure")
        assert bool(status.get("forced_stop")) == (mode != "cooperative")
        if mode != "cooperative":
            assert time.monotonic() - started < 5
        assert "BrokenPipeError" not in stderr.decode()
        events = statusfile.with_name("events.jsonl").read_text(encoding="utf-8")
        assert signal.Signals(signum).name in events
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
        if pid and running(pid):
            os.kill(pid, signal.SIGKILL)


@POSIX
@pytest.mark.parametrize("failure", [False, True])
def test_launch_restores_signal_handlers_on_every_return(private_home, monkeypatch, failure):
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP)}

    def fake_launch(request, pending):
        assert all(signal.getsignal(sig) != handler for sig, handler in before.items())
        if failure:
            raise OSError("fake launch failure")
        return "result"

    monkeypatch.setattr(supervisor, "_launch", fake_launch)
    if failure:
        with pytest.raises(OSError, match="fake launch failure"):
            supervisor.launch(None)
    else:
        assert supervisor.launch(None) == "result"
    assert {sig: signal.getsignal(sig) for sig in before} == before


def test_analysis_uses_current_interpreter(private_home, tmp_path, monkeypatch):
    from training_tracker.launcher import trace_cli

    spec = tmp_path / "spec.py"
    spec.touch()
    reader = SimpleNamespace(
        is_imported=lambda: False,
        launch=lambda: {},
        provenance=lambda: {},
        paths=SimpleNamespace(root=tmp_path),
        id="test-run",
    )
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(cli, "_resolve", lambda run: reader)
    monkeypatch.setattr(trace_cli, "list_results", lambda root: [])
    seen = []

    def fake_run(argv, **kwargs):
        seen.append(argv)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(trace_cli.subprocess, "run", fake_run)
    args = argparse.Namespace(
        run="test-run",
        spec=str(spec),
        backend=None,
        env=None,
        checkpoint="latest",
        what=None,
        option=[],
        check=False,
        json=False,
    )
    assert trace_cli.cmd_analyze(args) == 0
    assert seen[0][0] == sys.executable


@POSIX
def test_launch_does_not_install_handlers_in_worker_thread(monkeypatch):
    seen = []
    monkeypatch.setattr(supervisor, "_launch", lambda *args: seen.append("launched"))

    def forbidden(*args):
        raise AssertionError("signal.signal called in worker thread")

    monkeypatch.setattr(signal, "signal", forbidden)
    worker = threading.Thread(target=supervisor.launch, args=(None,))
    worker.start()
    worker.join(timeout=5)
    assert seen == ["launched"]
