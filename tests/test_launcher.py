"""The launcher: supervision, final states, stop, resume, environments, backends."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from training_tracker import backends
from training_tracker.backends.base import Backend
from training_tracker.launcher import envspec
from training_tracker.launcher.cli import main as cli_main
from training_tracker.launcher.supervisor import (
    EnvironmentMissing,
    LaunchRequest,
    RunStillRunning,
    launch,
)
from training_tracker.settings import global_config_path
from training_tracker.store import RunReader, list_runs, validate_run_dir


def _script(tmp_path: Path, body: str) -> list[str]:
    path = tmp_path / "train.py"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return [sys.executable, str(path)]


def _launch(command, **kwargs) -> tuple[RunReader, object]:
    kwargs.setdefault("echo", False)
    kwargs.setdefault("telemetry_interval", 0.3)
    result = launch(LaunchRequest(command=command, **kwargs))
    return RunReader(result.run_dir), result


INSTRUMENTED = """
    import sys, time
    import training_tracker as tt
    run = tt.init(project="from-script", config={"lr": 0.1})
    print("hello from the script")
    print("warning text", file=sys.stderr)
    for step in range(5):
        run.log({"loss": 1.0 / (step + 1)})
        time.sleep(0.1)
    run.finish()
"""


def test_instrumented_script_is_recorded_end_to_end(store, tmp_path):
    reader, result = _launch(
        _script(tmp_path, INSTRUMENTED) + ["lr=0.5"],
        project="from-flag",
        question="does it launch?",
        tags=["t"],
    )
    assert result.state == "finished" and result.exit_code == 0
    assert validate_run_dir(reader.paths.root) == []
    meta = reader.meta()
    assert meta["project"] == "from-flag", "an explicit --project wins over the script's"
    assert meta["question"] == "does it launch?" and meta["launcher"] is True
    assert reader.config()["lr"] == 0.5, "overrides after the script reach the SDK"
    assert len(reader.series()["loss"]) == 5
    assert "hello from the script" in reader.log_tail("stdout")
    assert "warning text" in reader.log_tail("stderr")
    assert reader.system(), "the supervisor samples telemetry from outside the process"
    status = reader.status()
    assert status["supervised"] is True and status["exit_code"] == 0
    assert status["pid"] != status["supervisor_pid"]


def test_script_that_never_calls_init_still_gets_a_complete_record(store, tmp_path):
    reader, result = _launch(_script(tmp_path, 'print("plain script")'), project="plain")
    assert result.state == "finished"
    assert validate_run_dir(reader.paths.root, require_instrumented=False) == []
    meta = reader.meta()
    assert meta["instrumented"] is False and meta["project"] == "plain"
    assert reader.provenance()["environment"]["inspected"] is False
    assert "plain script" in reader.log_tail("stdout")


def test_crash_is_recorded_as_failed_with_the_error(store, tmp_path):
    reader, result = _launch(
        _script(
            tmp_path,
            """
            import training_tracker as tt
            run = tt.init(project="p")
            run.log({"loss": 1.0})
            raise ValueError("boom at step 1")
            """,
        )
    )
    assert result.state == "failed" and result.exit_code == 1
    failure = reader.status()["failure"]
    assert failure["type"] == "ValueError" and "boom at step 1" in failure["message"]
    assert len(reader.series()["loss"]) == 1, "points logged before the crash are kept"


def test_hard_exit_without_finish_is_failed_and_oom_is_flagged(store, tmp_path):
    reader, result = _launch(
        _script(
            tmp_path,
            """
            import os, sys
            import training_tracker as tt
            run = tt.init(project="p")
            sys.stderr.write("RuntimeError: HIP out of memory. Tried to allocate 2.00 GiB\\n")
            sys.stderr.flush()
            os._exit(9)   # no atexit handlers run: the SDK never gets to finish
            """,
        )
    )
    assert result.state == "failed" and result.exit_code == 9
    assert reader.status()["failure"]["type"] == "ExitCode"
    assert "oom" in [e["type"] for e in reader.events()]


def test_command_that_cannot_start_is_a_failed_run(store, tmp_path):
    reader, result = _launch([str(tmp_path / "does-not-exist.exe")])
    assert result.state == "failed" and result.exit_code is None
    assert reader.status()["failure"]["type"] == "LaunchError"
    # This process launched it and lives on, as a queue worker does: the run is not held.
    from training_tracker.store.reader import run_being_written

    assert reader.status()["supervisor_pid"] is None
    assert run_being_written(reader.status()) is False


LOOP_UNTIL_STOPPED = """
    import time
    import training_tracker as tt
    run = tt.init(project="p")
    step = 0
    while not run.should_stop():
        run.log({"loss": 1.0}, step=step)
        step += 1
        time.sleep(0.05)
    print("stopping cleanly")
    run.finish()
"""


def _stop_when_running(delay: float = 1.5) -> threading.Thread:
    """Request a stop for the only run in the store once it has started."""

    def stopper() -> None:
        deadline = time.time() + 30
        while time.time() < deadline:
            runs = list_runs()
            if runs and runs[-1].status().get("state") == "running":
                time.sleep(delay)
                runs[-1].paths.stop_file.touch()
                return
            time.sleep(0.1)

    thread = threading.Thread(target=stopper, daemon=True)
    thread.start()
    return thread


def test_stop_file_stops_the_run_gracefully(store, tmp_path):
    stopper = _stop_when_running()
    reader, result = _launch(_script(tmp_path, LOOP_UNTIL_STOPPED))
    stopper.join(timeout=5)
    assert result.state == "stopped" and result.exit_code == 0
    assert "stopping cleanly" in reader.log_tail("stdout")
    assert not reader.status().get("forced_stop")


def test_run_that_ignores_the_stop_request_is_killed_after_the_grace_period(store, tmp_path):
    stopper = _stop_when_running(delay=0.5)
    started = time.time()
    reader, result = _launch(
        _script(
            tmp_path,
            """
            import time
            import training_tracker as tt
            run = tt.init(project="p")
            while True:          # never checks should_stop()
                time.sleep(0.1)
            """,
        ),
        stop_grace=1.5,
    )
    stopper.join(timeout=5)
    assert result.state == "stopped"
    assert reader.status()["forced_stop"] is True
    assert "stop_forced" in [e["type"] for e in reader.events()]
    assert time.time() - started < 40


RESUMABLE = """
    import pickle, sys
    import training_tracker as tt
    run = tt.init(project="p", config={"steps": 6, "crash_at": -1})
    start = 0
    if run.resumed and run.checkpoints.latest() is not None:
        with open(run.checkpoints.latest(), "rb") as handle:
            start = pickle.load(handle)["step"]
        print(f"resumed at {start}")
    for step in range(start, run.config.steps):
        run.log({"loss": float(step)}, step=step)
        if step == 2:
            run.checkpoints.save({"step": 3}, step=3)
        if step == run.config.crash_at and not run.resumed:
            sys.exit(7)
    run.finish()
"""


def test_killed_run_resumes_to_one_continuous_series(store, tmp_path):
    command = _script(tmp_path, RESUMABLE) + ["crash_at=4"]
    reader, result = _launch(command)
    assert result.state == "failed" and result.exit_code == 7
    assert [p[0] for p in reader.series()["loss"]] == [0, 1, 2, 3, 4]

    time.sleep(0.05)
    resumed_reader, resumed = _launch(command, resume_dir=reader.paths.root)
    assert resumed.run_id == result.run_id, "resume reuses the run, it does not create another"
    assert resumed.state == "finished"
    assert "resumed at 3" in resumed_reader.log_tail("stdout")
    assert [p[0] for p in resumed_reader.series()["loss"]] == [0, 1, 2, 3, 4, 5]
    assert len(list_runs()) == 1


def _end_as(reader: RunReader, state: str) -> None:
    status = json.loads(reader.paths.status_json.read_text(encoding="utf-8"))
    status.update(state=state, failure={"type": "Old", "message": "from the first session"})
    reader.paths.status_json.write_text(json.dumps(status), encoding="utf-8")


def test_a_resumed_script_that_dies_before_the_sdk_is_a_failure(store, tmp_path):
    reader, _ = _launch(_script(tmp_path, "print('first session')"))
    _end_as(reader, "stopped")
    crash = tmp_path / "crash.py"
    crash.write_text("import sys\nsys.exit(3)\n", encoding="utf-8")
    again, result = _launch([sys.executable, str(crash)], resume_dir=reader.paths.root)
    assert result.state == "failed" and result.exit_code == 3
    assert again.status()["failure"]["type"] == "ExitCode"


def test_a_resumed_script_that_ends_well_is_not_left_as_failed(store, tmp_path):
    command = _script(tmp_path, "print('no sdk here')")
    reader, _ = _launch(command)
    _end_as(reader, "failed")
    again, result = _launch(command, resume_dir=reader.paths.root)
    assert result.state == "finished"
    assert not again.status().get("failure")


def test_a_run_whose_process_is_alive_is_not_resumed(store, tmp_path):
    command = _script(tmp_path, "print('first session')")
    reader, _ = _launch(command)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        status = json.loads(reader.paths.status_json.read_text(encoding="utf-8"))
        # As a search leaves it when its own process is killed: running, the child alive.
        status.update(state="running", pid=other.pid, session_started_at=time.time())
        status.pop("host", None)
        reader.paths.status_json.write_text(json.dumps(status), encoding="utf-8")
        before = reader.paths.status_json.read_bytes()
        with pytest.raises(RunStillRunning, match="still running"):
            _launch(command, resume_dir=reader.paths.root)
        assert reader.paths.status_json.read_bytes() == before
    finally:
        other.kill()
        other.wait()


def test_resuming_in_a_missing_environment_leaves_the_run_as_it_ended(store, tmp_path):
    command = _script(tmp_path, "print('first session')")
    reader, _ = _launch(command)
    before = reader.paths.status_json.read_bytes()
    record = reader.paths.events
    events = record.read_bytes() if record.exists() else None
    missing = envspec.from_flag(f"venv:{tmp_path / 'venv-typo'}")
    with pytest.raises(EnvironmentMissing):
        _launch(["python", command[1]], resume_dir=reader.paths.root, env_spec=missing)
    assert reader.paths.status_json.read_bytes() == before
    assert (record.read_bytes() if record.exists() else None) == events


# --- environments ----------------------------------------------------------


@pytest.mark.parametrize("flag", ["pixi:", "pixi:-e", "pixi:--manifest-path@x", "-x"])
def test_an_environment_name_that_reads_as_an_option_is_refused(tmp_path, monkeypatch, flag):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="not the name of an environment"):
        envspec.from_flag(flag)


def test_env_flag_forms(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert envspec.from_flag("rocm-nightly") == envspec.EnvSpec("pixi", name="rocm-nightly")
    spec = envspec.from_flag("pixi:dml@other/pixi.toml")
    assert spec.name == "dml" and Path(spec.manifest) == (tmp_path / "other/pixi.toml").resolve()
    assert envspec.from_flag("venv:.venv").kind == "venv"
    assert envspec.from_flag("python:py/python.exe").kind == "python"


def test_backend_environment_mapping_is_read_from_the_machine_config(store):
    store.mkdir(parents=True, exist_ok=True)
    global_config_path().write_text(
        "[backends.environments]\n"
        'rocm = { venv = "D:/venvs/rocm" }\n'
        'directml = { pixi = "dml", manifest = "ws/pixi.toml" }\n'
        'cpu = "sci"\n',
        encoding="utf-8",
    )
    configured = envspec.configured_backends()
    assert configured["rocm"].kind == "venv"
    assert configured["directml"].name == "dml"
    assert (
        Path(configured["directml"].manifest)
        == (global_config_path().parent / "ws/pixi.toml").resolve()
    )
    assert configured["cpu"] == envspec.EnvSpec("pixi", name="sci")
    assert envspec.for_backend("cuda") is None


def test_venv_build_swaps_the_interpreter_and_cleans_the_environment(tmp_path):
    interpreter = envspec.venv_python(str(tmp_path / "venv"))
    interpreter.parent.mkdir(parents=True)
    interpreter.write_bytes(b"")
    inside = os.path.join(sys.prefix, "Library", "bin")
    env = {
        "PATH": os.pathsep.join([inside, r"C:\Windows\System32"]),
        "PIXI_ENVIRONMENT_NAME": "default",
        "CONDA_PREFIX": sys.prefix,
        "SSL_CERT_DIR": os.path.join(sys.prefix, "ssl"),
        "KEEP_ME": "1",
    }
    spec = envspec.EnvSpec("venv", path=str(tmp_path / "venv"))
    argv, built = envspec.build(spec, ["python", "train.py", "lr=1"], env)
    assert argv == [str(interpreter), "train.py", "lr=1"]
    assert built["VIRTUAL_ENV"] == str(tmp_path / "venv")
    assert built["KEEP_ME"] == "1"
    for leaked in ("PIXI_ENVIRONMENT_NAME", "CONDA_PREFIX", "SSL_CERT_DIR"):
        assert leaked not in built, f"{leaked} describes the launcher's environment"
    entries = built["PATH"].split(os.pathsep)
    assert entries[0] == str(interpreter.parent)
    assert inside not in entries, "the launcher's own environment must not shadow the target"


def test_pixi_build_prefixes_the_command():
    spec = envspec.EnvSpec("pixi", name="dml", manifest="X:/ws/pixi.toml")
    argv, _ = envspec.build(spec, ["python", "train.py"], {"PATH": ""})
    assert argv == ["pixi", "run", "-e", "dml", "--manifest-path", "X:/ws/pixi.toml",
                    "python", "train.py"]  # fmt: skip


def test_missing_venv_interpreter_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        envspec.build(envspec.EnvSpec("venv", path=str(tmp_path / "nope")), ["python"], {})


# --- backend selection -----------------------------------------------------


class _Fake(Backend):
    def __init__(self, name: str, available: bool) -> None:
        self.name = name
        self._available = available

    def available(self) -> bool:
        return self._available


@pytest.fixture
def fake_backends(monkeypatch):
    registry = {
        "rocm": _Fake("rocm", False),
        "cuda": _Fake("cuda", False),
        "directml": _Fake("directml", True),
        "cpu": _Fake("cpu", True),
    }
    monkeypatch.setattr(backends, "_REGISTRY", registry)
    return registry


def test_default_order_picks_the_first_available_backend(fake_backends):
    backend, selected_by, fallback_from = backends.resolve()
    assert (backend.name, selected_by, fallback_from) == ("directml", "default", None)
    assert backends.available_backends() == ["directml", "cpu"]


def test_machine_preference_overrides_the_default_order(fake_backends):
    backend, selected_by, _ = backends.resolve(preference=["cpu", "directml"])
    assert (backend.name, selected_by) == ("cpu", "machine_preference")


def test_explicit_request_wins(fake_backends):
    backend, selected_by, fallback_from = backends.resolve("cpu", preference=["directml"])
    assert (backend.name, selected_by, fallback_from) == ("cpu", "explicit", None)


def test_unavailable_request_falls_back_and_says_so(fake_backends):
    backend, selected_by, fallback_from = backends.resolve("rocm")
    assert (backend.name, selected_by, fallback_from) == ("directml", "fallback", "rocm")


def test_unavailable_request_raises_in_strict_mode(fake_backends):
    with pytest.raises(backends.BackendUnavailable):
        backends.resolve("rocm", strict=True)


def test_unknown_backend_name_is_an_error(fake_backends):
    with pytest.raises(KeyError, match="unknown backend"):
        backends.resolve("quantum")


def test_real_registry_has_the_four_builtin_backends_and_cpu_is_available():
    assert set(backends.names()) >= {"rocm", "cuda", "directml", "cpu"}
    assert backends.get("cpu").available()


# --- command line ----------------------------------------------------------


def test_cli_run_ls_show_compare_tag_rm(store, tmp_path, capsys):
    command = _script(tmp_path, INSTRUMENTED)
    assert cli_main(["run", "--quiet", "--name", "first", "--", *command, "lr=0.1"]) == 0
    assert cli_main(["run", "--quiet", "--name", "second", "--", *command, "lr=0.9"]) == 0
    capsys.readouterr()

    assert cli_main(["ls"]) == 0
    listing = capsys.readouterr().out
    assert "first" in listing and "second" in listing and "finished" in listing

    assert cli_main(["show", "first"]) == 0
    shown = capsys.readouterr().out
    assert "lr = 0.1" in shown and "loss" in shown

    assert cli_main(["compare", "first", "second"]) == 0
    compared = capsys.readouterr().out
    assert "what differs: config" in compared and "0.9" in compared

    assert cli_main(["validate", "first"]) == 0
    assert cli_main(["tag", "first", "--add", "keeper", "--note", "good one"]) == 0
    assert find_tags("first") == ["keeper"]

    # launch() ran in this test process; model its supervisor having exited.
    second = next(r for r in list_runs() if r.meta().get("name") == "second")
    from training_tracker._util import atomic_write_json

    atomic_write_json(second.paths.status_json, {**second.status(), "supervisor_pid": None})
    assert cli_main(["rm", "second"]) == 0
    assert [r.meta()["name"] for r in list_runs()] == ["first"]
    assert len(list((store / "trash").iterdir())) == 1


def find_tags(ref: str) -> list[str]:
    from training_tracker.store import find_run

    return find_run(ref).annotations()["tags"]


def test_cli_failing_run_returns_the_exit_code(store, tmp_path):
    command = _script(tmp_path, "import sys; sys.exit(3)")
    assert cli_main(["run", "--quiet", "--", *command]) == 3


def test_cli_unknown_run_is_a_clean_error(store, capsys):
    assert cli_main(["show", "nope"]) == 3
    assert "no runs" in capsys.readouterr().err


def test_a_resumed_run_is_marked_as_starting_under_the_store_lock(store, tmp_path, monkeypatch):
    import contextlib

    from training_tracker.store import trash as trash_store

    command = _script(tmp_path, RESUMABLE) + ["crash_at=4"]
    reader, result = _launch(command)
    assert result.state == "failed"
    seen = []

    def state():
        return json.loads(reader.paths.status_json.read_text(encoding="utf-8")).get("state")

    @contextlib.contextmanager
    def lock(home=None, timeout=None):
        assert Path(home) == reader.paths.root.parent.parent
        before = state()
        yield
        seen.append((before, state()))

    monkeypatch.setattr(trash_store, "store_lock", lock)
    _, resumed = _launch(command, resume_dir=reader.paths.root)
    assert resumed.state == "finished"
    # A cleanup holding the lock sees the run as it ended, or as one about to start.
    assert ("failed", "created") in seen


def test_a_finished_job_is_not_held_by_the_process_that_supervised_it(store, tmp_path):
    from training_tracker.store.reader import run_being_written

    # This process supervised it and lives on, as a queue worker does with its next job.
    reader, result = _launch(_script(tmp_path, INSTRUMENTED))
    assert result.state == "finished"
    assert reader.status()["supervisor_pid"] is None
    assert run_being_written(reader.status()) is False
    plain, _ = _launch(_script(tmp_path, 'print("plain script")'))
    assert plain.status()["supervisor_pid"] is None and plain.status()["exit_code"] == 0


LINGERING = """
    import subprocess, sys
    # A process the script leaves behind keeps the script's output open after it has gone.
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    open(sys.argv[1], "w").write(str(child.pid))
    print("the script itself is done")
"""


def _end_left_behind(note: Path) -> None:
    import signal

    try:
        os.kill(int(note.read_text()), signal.SIGTERM)
    except (OSError, ValueError):
        pass


@pytest.mark.parametrize("breaks", [False, True])
def test_a_job_whose_output_is_still_held_open_stays_held(store, tmp_path, monkeypatch, breaks):
    from training_tracker.launcher import supervisor
    from training_tracker.store import list_runs

    monkeypatch.setattr(supervisor, "PUMP_JOIN_S", 0.3)
    note = tmp_path / "left-behind.pid"
    if breaks:
        # The same holds when the supervisor fails after the script has ended.
        def broken(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(supervisor, "_finalize_uninstrumented", broken)
    try:
        if breaks:
            with pytest.raises(OSError, match="disk full"):
                _launch(_script(tmp_path, LINGERING) + [str(note)])
        else:
            _launch(_script(tmp_path, LINGERING) + [str(note)])
        (reader,) = list_runs(store)
        assert reader.state() == ("failed" if breaks else "finished")
        # The thread that copies the output may still write to the log: not let go of.
        # Where the failure's cleanup can end what was left behind (it is in the script's
        # process group on POSIX), every writer has ended and the run is let go of.
        ended = breaks and sys.platform != "win32"
        assert reader.status()["supervisor_pid"] == (None if ended else os.getpid())
    finally:
        _end_left_behind(note)


def test_a_sampler_that_is_stuck_keeps_the_job_held(store, tmp_path, monkeypatch):
    from training_tracker.launcher import supervisor

    real = supervisor.Sampler.stop

    hold = threading.Event()

    def stop(self):
        real(self)
        # As when a sample had not come back when the wait ended.
        self.lingering = True
        self._worker = threading.Thread(target=hold.wait, daemon=True)
        self._worker.start()

    monkeypatch.setattr(supervisor.Sampler, "stop", stop)
    command = _script(tmp_path, 'print("plain script")')
    try:
        reader, result = _launch(command)
        assert result.state == "finished"
        assert reader.status()["supervisor_pid"] == os.getpid()
        # The process that supervised it does not resume it over its own late writer,
        # by whatever spelling of the directory, and a failed write does not lose the entry.
        with pytest.raises(RunStillRunning):
            _launch(command, resume_dir=reader.paths.root)
        spelt = reader.paths.root.parent / "." / reader.paths.root.name.upper()
        if os.path.normcase("A") == "a":
            with pytest.raises(RunStillRunning):
                _launch(command, resume_dir=spelt)
        assert supervisor._held(
            reader.paths.root.parent / ".." / "runs" / reader.id, reader.status()
        )
    finally:
        hold.set()
    monkeypatch.setattr(supervisor.Sampler, "stop", real)
    key = supervisor._run_key(reader.paths.root)
    for _ in range(100):
        if supervisor._unfinished[supervisor._run_key(reader.paths.root)]():
            break
        time.sleep(0.05)
    # A release that cannot be written is tried again, not forgotten.
    real_write = supervisor.atomic_write_json

    def full(path, value, *args, **kwargs):
        raise OSError("no space left")

    monkeypatch.setattr(supervisor, "atomic_write_json", full)
    supervisor._release_finished()
    assert key in supervisor._unfinished and reader.status()["supervisor_pid"] == os.getpid()
    monkeypatch.setattr(supervisor, "atomic_write_json", real_write)
    # Once that writer has ended, the next launch of anything lets the run go.
    other, _ = _launch(command)
    assert reader.status()["supervisor_pid"] is None and other.id != reader.id
    assert key not in supervisor._unfinished
    _, again = _launch(command, resume_dir=reader.paths.root)
    assert again.state == "finished"


def test_a_sampler_says_whether_its_thread_ended():
    from training_tracker.probes import Sampler

    release = threading.Event()
    emitted, closed = [], []
    sampler = Sampler(emitted.append, interval=0.2, extra=lambda: {"extra/x": 1.0})
    sampler.probes = [type("Probe", (), {"close": lambda self: closed.append(1)})()]
    sampler._thread = threading.Thread(target=release.wait, daemon=True)
    sampler._thread.start()
    sampler.stop_wait = 0.05
    sampler.stop()
    assert sampler.lingering is True
    # No last sample is asked of a sampler that is stuck, and its probes are left alone.
    assert emitted == [] and closed == []
    release.set()
    quick = Sampler(lambda record: None, interval=0.2)
    quick.start(probes=[])
    quick.stop()
    assert quick.lingering is False


def test_a_sampler_whose_wait_failed_has_not_ended_while_its_thread_lives():
    from training_tracker.probes import Sampler

    release = threading.Event()

    class Unwaitable(threading.Thread):
        def join(self, timeout=None):
            if not release.is_set():
                raise OverflowError("timeout value is too large")
            super().join(timeout)

    sampler = Sampler(lambda record: None, interval=0.2)
    sampler.probes = []
    sampler._thread = Unwaitable(target=release.wait, daemon=True)
    sampler._thread.start()
    with pytest.raises(OverflowError):
        sampler.stop()
    assert sampler.ended() is False
    release.set()
    sampler._worker.join(5)
    assert sampler.ended() is True


def test_a_launch_that_fails_lets_go_even_when_its_record_cannot_be_completed(
    store, tmp_path, monkeypatch
):
    from training_tracker.launcher import supervisor
    from training_tracker.store import list_runs
    from training_tracker.store.reader import run_being_written

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(supervisor, "_finalize_uninstrumented", broken)
    with pytest.raises(OSError, match="disk full"):
        _launch([str(tmp_path / "does-not-exist.exe")])
    (reader,) = list_runs(store)
    assert reader.status()["supervisor_pid"] is None
    assert run_being_written(reader.status()) is False
    # And when the failure itself cannot be written: the first error is the one raised.
    real = supervisor.atomic_write_json
    writes = []

    def refusing(path, data):
        writes.append(data)
        if data.get("failure") and "supervisor_pid" in data and data["supervisor_pid"]:
            raise OSError("no space for the failure")
        return real(path, data)

    monkeypatch.setattr(supervisor, "atomic_write_json", refusing)
    with pytest.raises(OSError, match="no space for the failure"):
        _launch([str(tmp_path / "does-not-exist.exe")])
    assert writes[-1]["supervisor_pid"] is None


def test_supervision_that_fails_stops_its_sampler_before_letting_go(store, tmp_path, monkeypatch):
    from training_tracker.launcher import supervisor
    from training_tracker.store import list_runs

    stopped = []
    real_stop = supervisor.Sampler.stop

    def stop(self):
        stopped.append(self._thread is not None and self._thread.is_alive())
        real_stop(self)

    def broken(*args, **kwargs):
        raise OSError("the stop file could not be replaced")

    monkeypatch.setattr(supervisor.Sampler, "stop", stop)
    # The error comes while the script runs, before the sampler's ordinary stop.
    monkeypatch.setattr(supervisor, "read_stop", broken)
    with pytest.raises(OSError, match="could not be replaced"):
        _launch(_script(tmp_path, "import time; time.sleep(30)"))
    (reader,) = list_runs(store)
    assert stopped == [True]  # it was sampling, and was stopped by the cleanup
    assert reader.status()["supervisor_pid"] is None and reader.state() == "failed"


def test_a_tracker_that_cannot_be_prepared_is_a_failed_run_and_not_held(
    store, tmp_path, monkeypatch
):
    from training_tracker.launcher import supervisor
    from training_tracker.store.reader import run_being_written

    def unwritable():
        raise PermissionError(13, "the cache directory cannot be written")

    monkeypatch.setattr(supervisor, "_sdk_path", unwritable)
    reader, result = _launch(_script(tmp_path, 'print("never runs")'))
    assert result.state == "failed" and result.exit_code is None
    status = reader.status()
    assert status["failure"]["type"] == "LaunchError" and "PermissionError" in str(status)
    assert status["supervisor_pid"] is None and run_being_written(status) is False


class _SlowProbe:
    """A probe whose sample, or whose closing, waits to be let go."""

    name = "slow"

    def __init__(self, hold_sample=None, hold_close=None):
        self.hold_sample, self.hold_close = hold_sample, hold_close
        self.asked = threading.Event()
        self.closed = threading.Event()

    def available(self):
        return True

    def sample(self, pid):
        self.asked.set()
        if self.hold_sample is not None:
            self.hold_sample.wait(10)
        return {"proc/rss_mb": 7.0}

    def close(self):
        if self.hold_close is not None:
            self.hold_close.wait(10)
        self.closed.set()


def test_a_short_run_whose_only_sample_is_stuck_does_not_hold_up_the_stop():
    from training_tracker.probes import Sampler

    release = threading.Event()
    probe = _SlowProbe(hold_sample=release)
    emitted = []
    sampler = Sampler(emitted.append, interval=30)
    sampler.stop_wait = 0.2
    sampler.start(probes=[probe])
    began = time.monotonic()
    sampler.stop()  # before the first interval: the only sample is the last one
    assert time.monotonic() - began < 5 and sampler.lingering is True
    assert probe.asked.is_set() and emitted == [] and not probe.closed.is_set()
    # When the sample comes back it is written, and the probes are closed after all.
    release.set()
    assert probe.closed.wait(5)
    assert [record["m"] for record in emitted] == [{"proc/rss_mb": 7.0}]
    assert sampler.peaks == {"proc/rss_mb": 7.0}


def test_a_probe_that_does_not_close_does_not_hold_up_the_stop():
    from training_tracker.probes import Sampler

    release = threading.Event()
    probe = _SlowProbe(hold_close=release)
    emitted = []
    sampler = Sampler(emitted.append, interval=30)
    sampler.stop_wait = 0.5
    sampler.start(probes=[probe])
    sampler.stop()
    assert sampler.lingering is True and len(emitted) == 1
    release.set()
    assert probe.closed.wait(5)


def test_an_ordinary_stop_takes_the_last_sample_and_closes_the_probes():
    from training_tracker.probes import Sampler

    probe = _SlowProbe()
    emitted = []
    sampler = Sampler(emitted.append, interval=30)
    sampler.start(probes=[probe])
    sampler.stop()
    assert sampler.lingering is False and len(emitted) == 1 and probe.closed.is_set()
    sampler.stop()  # a second stop asks for nothing more
    assert len(emitted) == 1


def test_a_sampler_is_not_started_twice_and_a_close_that_hangs_is_not_waited_for():
    from training_tracker.probes import Sampler

    sampler = Sampler(lambda record: None, interval=30)
    sampler.start(probes=[])
    sampler.stop()
    with pytest.raises(RuntimeError, match="not started again"):
        sampler.start(probes=[])

    # A thread that never started: the probes are closed on a thread of their own.
    release = threading.Event()
    probe = _SlowProbe(hold_close=release)
    unstarted = Sampler(lambda record: None)
    unstarted.probes = [probe]
    unstarted.stop_wait = 0.2
    unstarted._thread = threading.Thread(target=lambda: None)
    began = time.monotonic()
    unstarted.stop()
    assert time.monotonic() - began < 5 and unstarted.lingering is True
    release.set()
    assert probe.closed.wait(5)


def test_a_run_a_live_supervisor_still_holds_is_not_resumed_whatever_its_state(store, tmp_path):
    command = _script(tmp_path, "print('first session')")
    reader, _ = _launch(command)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        status = json.loads(reader.paths.status_json.read_text(encoding="utf-8"))
        # The script has ended the run and its supervisor is still at work.
        status.update(state="finished", supervisor_pid=other.pid, session_started_at=time.time())
        status.pop("host", None)
        reader.paths.status_json.write_text(json.dumps(status), encoding="utf-8")
        before = reader.paths.status_json.read_bytes()
        with pytest.raises(RunStillRunning, match="still running"):
            _launch(command, resume_dir=reader.paths.root)
        with pytest.raises(SystemExit, match="still running"):
            cli_main(["resume", reader.id])
        assert reader.paths.status_json.read_bytes() == before
        # A notebook that finished its run and lives on does not hold it.
        status.update(supervisor_pid=None, pid=other.pid)
        reader.paths.status_json.write_text(json.dumps(status), encoding="utf-8")
        _, result = _launch(command, resume_dir=reader.paths.root)
        assert result.state == "finished"
    finally:
        other.kill()
        other.wait()


def test_a_supervisor_does_not_end_a_session_that_took_its_run_over(store, tmp_path, monkeypatch):
    from training_tracker.launcher import supervisor
    from training_tracker.store import list_runs

    real = supervisor.Sampler.stop
    left = {}

    def stop(self):
        real(self)
        # As the script exits, another session's supervisor is in the status.
        (reader,) = list_runs(store)
        status = json.loads(reader.paths.status_json.read_text(encoding="utf-8"))
        status.update(state="running", supervisor_pid=os.getpid() + 1)
        reader.paths.status_json.write_text(json.dumps(status), encoding="utf-8")
        left["bytes"] = reader.paths.status_json.read_bytes()

    monkeypatch.setattr(supervisor.Sampler, "stop", stop)
    reader, result = _launch(_script(tmp_path, "print('plain script')"))
    assert result.state == "superseded"
    assert reader.paths.status_json.read_bytes() == left["bytes"]


def test_a_resume_asks_again_where_it_writes_its_claim(store, tmp_path, monkeypatch):
    import contextlib

    from training_tracker.launcher import supervisor

    marker = tmp_path / "ran.txt"
    command = _script(tmp_path, f"open({str(marker)!r}, 'w').write('x')")
    reader, _ = _launch(command)
    marker.unlink()
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    real = supervisor.run_lock_if_free

    @contextlib.contextmanager
    def another_resume_first(root):
        with real(root) as held:
            # Between this resume's first look and its claim, another one made its own.
            status = json.loads(reader.paths.status_json.read_text(encoding="utf-8"))
            status.update(state="created", supervisor_pid=other.pid, session_started_at=time.time())
            status.pop("host", None)
            reader.paths.status_json.write_text(json.dumps(status), encoding="utf-8")
            yield held

    monkeypatch.setattr(supervisor, "run_lock_if_free", another_resume_first)
    try:
        # A stop asked of the session that holds the run, and the record of events.
        from training_tracker.store.control import request_stop

        request_stop(reader.paths.stop_file)
        stop_before = reader.paths.stop_file.read_bytes()
        events = reader.paths.events
        events_before = events.read_bytes() if events.exists() else None
        with pytest.raises(RunStillRunning, match="still running"):
            _launch(command, resume_dir=reader.paths.root)
        assert not marker.exists()
        assert reader.status()["supervisor_pid"] == other.pid
        # The resume that was refused took nothing away and recorded no launch.
        assert reader.paths.stop_file.read_bytes() == stop_before
        assert (events.read_bytes() if events.exists() else None) == events_before
    finally:
        other.kill()
        other.wait()


def test_a_run_another_session_took_over_is_not_reported_as_a_success(store, tmp_path, monkeypatch):
    from training_tracker.launcher import cli, supervisor

    reader, _ = _launch(_script(tmp_path, "print('first session')"))
    lost = supervisor.LaunchResult(reader.id, reader.paths.root, "superseded", 0)
    monkeypatch.setattr(cli, "launch", lambda request: lost)
    assert cli_main(["resume", reader.id]) == 1


def test_a_failed_supervision_holds_the_run_while_its_sampler_may_write(
    store, tmp_path, monkeypatch
):
    from training_tracker.launcher import supervisor
    from training_tracker.store import list_runs

    real = supervisor.Sampler.stop
    hold = threading.Event()

    def stop(self):
        real(self)
        # As when a sample had not come back when the wait ended.
        self.lingering = True
        self._worker = threading.Thread(target=hold.wait, daemon=True)
        self._worker.start()

    def broken(*args, **kwargs):
        raise OSError("the stop file could not be read")

    command = _script(tmp_path, "import time; time.sleep(30)")
    try:
        # Undone on their own: the fixtures that keep the test in its temporary store
        # and settings are patches too, and must outlast these.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(supervisor.Sampler, "stop", stop)
            patch.setattr(supervisor, "read_stop", broken)
            with pytest.raises(OSError, match="could not be read"):
                _launch(command)
        assert os.environ["TT_HOME"] == str(store)
        (reader,) = list_runs(store)
        key = supervisor._run_key(reader.paths.root)
        # What the record says and what this process remembers agree: the run is held.
        assert reader.state() == "failed" and reader.status()["supervisor_pid"] == os.getpid()
        assert key in supervisor._unfinished
        with pytest.raises(RunStillRunning):
            _launch(_script(tmp_path, "print('again')"), resume_dir=reader.paths.root)
    finally:
        hold.set()
    for _ in range(100):
        if supervisor._unfinished[key]():
            break
        time.sleep(0.05)
    # Once the late writer has ended the run is let go, and can be resumed.
    _, again = _launch(_script(tmp_path, "print('again')"), resume_dir=reader.paths.root)
    assert again.state == "finished" and key not in supervisor._unfinished
    assert reader.status()["supervisor_pid"] is None


def test_a_stop_request_that_cannot_be_removed_leaves_the_run_unclaimed(
    store, tmp_path, monkeypatch
):
    from training_tracker.store.control import request_stop

    command = _script(tmp_path, "print('plain script')")
    reader, _ = _launch(command)
    request_stop(reader.paths.stop_file)
    before = reader.paths.status_json.read_bytes()
    real = Path.unlink

    def unlink(self, *args, **kwargs):
        if self.name == reader.paths.stop_file.name:
            raise PermissionError("the stop file is read-only")
        return real(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "unlink", unlink)
        with pytest.raises(PermissionError, match="read-only"):
            _launch(command, resume_dir=reader.paths.root)
    assert os.environ["TT_HOME"] == str(store)
    # Nothing was claimed, so nothing holds the run, and the resume can be tried again.
    assert reader.paths.status_json.read_bytes() == before
    _, again = _launch(command, resume_dir=reader.paths.root)
    assert again.state == "finished"


def test_a_stop_asked_once_the_resume_can_be_seen_is_obeyed(store, tmp_path, monkeypatch):
    from training_tracker.launcher import supervisor
    from training_tracker.store.control import request_stop

    command = _script(tmp_path, "print('plain script')")
    reader, _ = _launch(command)
    real = supervisor.atomic_write_json
    asked = []

    def write(path, value, *args, **kwargs):
        real(path, value, *args, **kwargs)
        if Path(path) == reader.paths.status_json and value.get("state") == "created":
            if not asked:
                # Someone saw the new session and asked it to stop, at once.
                request_stop(reader.paths.stop_file)
                asked.append(True)

    monkeypatch.setattr(supervisor, "atomic_write_json", write)
    _, result = _launch(command, resume_dir=reader.paths.root)
    assert asked == [True] and result.state == "stopped"


def test_a_resumed_run_does_not_carry_the_old_process_id_into_its_new_session(
    store, tmp_path, monkeypatch
):
    from training_tracker.launcher import supervisor

    class Quiet:
        # No probe of the real machine: one that is slow to close would keep the first
        # session's claim, and the resume would be refused for a reason this test is not about.
        peaks: dict = {}
        lingering = False

        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        def stop(self):
            pass

        def ended(self):
            return True

    monkeypatch.setattr(supervisor, "Sampler", Quiet)
    command = _script(tmp_path, "print('plain script')")
    reader, _ = _launch(command)
    old = reader.status()["pid"]
    assert isinstance(old, int)
    seen = []
    real = supervisor.subprocess.Popen

    def popen(*args, **kwargs):
        # As the child starts: the id of the session before must not pass for this one.
        seen.append(reader.status().get("pid"))
        return real(*args, **kwargs)

    monkeypatch.setattr(supervisor.subprocess, "Popen", popen)
    _, again = _launch(command, resume_dir=reader.paths.root)
    assert seen == [None] and again.state == "finished"
    assert isinstance(reader.status()["pid"], int)


def test_a_resume_without_host_details_drops_the_host_an_earlier_session_recorded(
    store, tmp_path, monkeypatch
):
    from training_tracker import settings
    from training_tracker.launcher import supervisor

    command = _script(tmp_path, "print('plain script')")
    reader, _ = _launch(command)
    status = reader.status()
    status["host"] = "another-machine"
    reader.paths.status_json.write_text(json.dumps(status), encoding="utf-8")
    settings.global_config_path().write_text("[capture]\nhost_details = false\n", encoding="utf-8")
    settings._forget()
    seen = []
    real = supervisor.subprocess.Popen

    def popen(*args, **kwargs):
        # While the new session lives, nothing says the run is another machine's.
        seen.append(reader.status())
        return real(*args, **kwargs)

    monkeypatch.setattr(supervisor.subprocess, "Popen", popen)
    _, again = _launch(command, resume_dir=reader.paths.root)
    assert again.state == "finished"
    assert "host" not in seen[0] and supervisor._held(reader.paths.root, seen[0]) is False
    from training_tracker.store.reader import run_being_written

    assert run_being_written(seen[0]) is True
    assert "host" not in reader.status()


def test_a_launch_that_raises_before_its_script_starts_does_not_keep_the_run(
    store, tmp_path, monkeypatch
):
    from training_tracker.launcher import supervisor
    from training_tracker.store import list_runs
    from training_tracker.store.reader import run_being_written

    def refused(*args, **kwargs):
        raise ValueError("embedded null byte")

    monkeypatch.setattr(supervisor.subprocess, "Popen", refused)
    with pytest.raises(ValueError, match="null byte"):
        _launch(_script(tmp_path, "print('never runs')"))
    (reader,) = list_runs(store)
    status = reader.status()
    # A queue worker lives on after such an error, and must not hold a run nobody trains.
    assert status["supervisor_pid"] is None and status["state"] == "failed"
    assert run_being_written(status) is False
    assert supervisor._run_key(reader.paths.root) not in supervisor._unfinished


def test_a_run_is_one_run_however_its_directory_is_spelt(store, tmp_path, monkeypatch):
    from training_tracker.launcher import supervisor

    one, other = tmp_path / "runs" / "first", tmp_path / "runs" / "second"
    one.mkdir(parents=True)
    other.mkdir()
    assert supervisor._run_key(one) != supervisor._run_key(other)
    assert supervisor._run_key(one / ".." / "first") == supervisor._run_key(one)
    shouted = one.parent / "FIRST"
    if shouted.exists():
        # A volume that ignores letter case, where the platform's own folding may not (macOS).
        monkeypatch.setattr(os.path, "normcase", lambda path: path)
        assert supervisor._run_key(shouted) == supervisor._run_key(one)
    # A directory that is not there yet is still named, by its path.
    assert supervisor._run_key(tmp_path / "runs" / "later")


def test_a_run_renamed_while_its_writers_lingered_is_let_go_where_it_is_next_seen(
    store, tmp_path, monkeypatch
):
    from training_tracker._util import atomic_write_json, read_json
    from training_tracker.launcher import supervisor
    from training_tracker.store.layout import RunPaths

    monkeypatch.setattr(supervisor, "_unfinished", {})
    monkeypatch.setattr(supervisor, "_unfinished_at", {})
    old, new = tmp_path / "runs" / "before", tmp_path / "runs" / "after"
    RunPaths(old).ensure()
    atomic_write_json(
        RunPaths(old).status_json, {"state": "finished", "supervisor_pid": os.getpid()}
    )
    key = supervisor._run_key(old)
    supervisor._unfinished[key] = lambda: True
    old.rename(new)
    # Its writers have ended, and the place it was is empty: nothing to write, and the
    # run is not forgotten for that.
    supervisor._release_finished()
    if key == supervisor._run_key(new):
        # Known by its number: seen again under its new name, it is let go there.
        assert key in supervisor._unfinished
        supervisor._release_finished()
        assert key not in supervisor._unfinished
        assert read_json(RunPaths(new).status_json, {})["supervisor_pid"] is None
    else:
        # A volume that numbers no directory knows a run by its path alone.
        assert key in supervisor._unfinished


def test_a_run_that_ended_well_stays_so_when_its_last_write_is_refused(
    store, tmp_path, monkeypatch
):
    """Windows refuses a record that another program has open; that is no failed training."""
    from training_tracker.launcher import supervisor

    monkeypatch.setattr(supervisor, "_unfinished", {})
    command, real, refused = _script(tmp_path, "pass"), supervisor.read_for_change, []

    def in_use(path):
        status = real(path)
        if not refused and status.get("exit_code") == 0:
            refused.append(path)
            raise PermissionError(13, "Permission denied", str(path))
        return status

    monkeypatch.setattr(supervisor, "read_for_change", in_use)
    reader, result = _launch(command)
    assert refused and result.state == "finished" and result.exit_code == 0
    assert (reader.status()["state"], reader.status()["failure"]) == ("finished", None)
    # Not let go of yet, and not forgotten: this process's next launch does it.
    assert reader.status()["supervisor_pid"] == os.getpid()
    _launch(command)
    assert reader.status()["supervisor_pid"] is None and supervisor._unfinished == {}


def test_a_run_that_cannot_be_read_when_let_go_of_is_remembered(store, tmp_path, monkeypatch):
    from training_tracker.launcher import supervisor

    monkeypatch.setattr(supervisor, "_unfinished", {})
    reader, _ = _launch(_script(tmp_path, "pass"))
    path, real = reader.paths.status_json, supervisor.read_for_change
    path.write_text(json.dumps({**reader.status(), "supervisor_pid": os.getpid()}))

    def in_use(path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(supervisor, "read_for_change", in_use)
    supervisor._let_go_unstarted(reader.paths.root)
    supervisor._release_finished()
    assert supervisor._run_key(reader.paths.root) in supervisor._unfinished
    monkeypatch.setattr(supervisor, "read_for_change", real)
    supervisor._release_finished()
    assert supervisor._unfinished == {} and reader.status()["supervisor_pid"] is None


def test_a_launch_let_go_of_at_once_leaves_nothing_remembered(store, tmp_path, monkeypatch):
    from training_tracker._util import atomic_write_json
    from training_tracker.launcher import supervisor
    from training_tracker.store.layout import RunPaths

    monkeypatch.setattr(supervisor, "_unfinished", {})
    monkeypatch.setattr(supervisor, "_unfinished_at", {})
    for name in ("one", "two", "three"):
        root = tmp_path / "runs" / name
        RunPaths(root).ensure()
        atomic_write_json(
            RunPaths(root).status_json, {"state": "created", "supervisor_pid": os.getpid()}
        )
        supervisor._let_go_unstarted(root)
    assert supervisor._unfinished == {} and supervisor._unfinished_at == {}


def test_a_run_is_held_when_ending_its_process_fails_too(store, tmp_path):
    from training_tracker.launcher import supervisor

    real = supervisor.kill_process_tree

    def broken(*args, **kwargs):
        raise OSError("the stop file could not be read")

    def failing(proc, **kwargs):
        real(proc, **kwargs)
        raise RuntimeError("the process could not be ended")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(supervisor, "read_stop", broken)
        patch.setattr(supervisor, "kill_process_tree", failing)
        with pytest.raises(RuntimeError, match="could not be ended"):
            _launch(_script(tmp_path, "import time; time.sleep(30)"))
    (reader,) = list_runs(store)
    key = supervisor._run_key(reader.paths.root)
    # Nothing was recorded of the end, so this process must not let the run go.
    try:
        assert key in supervisor._unfinished
    finally:
        supervisor._unfinished.pop(key, None)
        supervisor._unfinished_at.pop(key, None)
