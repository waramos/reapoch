"""Runs a training command and watches it. See ARCHITECTURE.md §11.

The supervisor sits outside the training process. It prepares the run
directory, captures output, samples system telemetry, and writes the final
state, so a run is recorded correctly even when the script crashes or never
calls `tt.init()`.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import settings
from .._util import (
    atomic_write_json,
    kill_process_tree,
    new_run_id,
    now,
    own_process_group,
    private_mkdir,
    read_for_change,
    read_json,
    windows_kill_event,
)
from ..paths import runs_dir, tt_home
from ..probes import Sampler
from ..probes import provenance as prov
from ..sdk.config import REDACTED, redact_argv, redacted_values
from ..store.control import cancel_stop, read_stop, request_stop
from ..store.layout import SCHEMA_VERSION, TERMINAL_STATES, RunPaths
from ..store.reader import run_process_alive
from ..store.shareable import shareable_argv, shareable_launch, shareable_text
from ..store.trash import run_lock_if_free
from ..store.writer import JsonlWriter
from .envspec import EnvSpec, build
from .guard import agent_mode, launch_lock, record_launch_child

# Seconds a run gets to exit by itself after a stop request before it is killed.
STOP_GRACE_S = 60.0

# Seconds between asking a run's processes to end (SIGTERM) and killing them.
KILL_GRACE_S = 10.0
# How long the supervisor waits for each output stream to end after the script has.
PUMP_JOIN_S = 5.0

# A credential given on the command line is also taken out of the output the
# run prints, because scripts commonly print their arguments. Values shorter
# than this are left in: replacing every `1` or `abc` would wreck the log.
MIN_HIDDEN_CHARS = 8

_OOM = re.compile(
    r"out of memory|OutOfMemoryError|E_OUTOFMEMORY|std::bad_alloc|bad allocation|"
    r"DXGI_ERROR_DEVICE_REMOVED|not enough memory",
    re.IGNORECASE,
)


@dataclass
class LaunchRequest:
    command: list[str]
    env_spec: EnvSpec = field(default_factory=lambda: EnvSpec("current"))
    project: str | None = None
    name: str | None = None
    group: str | None = None
    tags: list[str] = field(default_factory=list)
    question: str | None = None
    prediction: str | None = None
    baseline: str | None = None
    backend: str | None = None
    strict_device: bool | None = None
    resume_dir: Path | None = None
    echo: bool = True
    telemetry_interval: float | None = None
    stop_grace: float = STOP_GRACE_S
    # Use this run id instead of generating one. Lets a queue record which run
    # a job became before the job has finished.
    run_id: str | None = None
    # Stop at the end of this epoch (counted over the whole run, resumes included), for a
    # search that trains its candidates in stages. The script has to say which epoch it
    # has completed: `run.should_stop(at="epoch", epoch=...)`, which the Trainer does.
    epoch_budget: int | None = None
    # Called once, after the command has started. `tt run --detach` uses it to tell
    # the terminal that the run exists; a command that cannot start never calls it.
    on_started: Callable[[], None] | None = None

    _SAVED = (
        "command",
        "project",
        "name",
        "group",
        "tags",
        "question",
        "prediction",
        "baseline",
        "backend",
        "strict_device",
    )

    def to_dict(self) -> dict[str, Any]:
        """The fields worth saving in a queue entry. JSON-serialisable."""
        data = {key: getattr(self, key) for key in self._SAVED}
        data["environment"] = self.env_spec.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LaunchRequest:
        fields = {key: data[key] for key in cls._SAVED if key in data}
        spec = EnvSpec(**(data.get("environment") or {"kind": "current"}))
        return cls(env_spec=spec, **fields)


@dataclass
class LaunchResult:
    run_id: str
    run_dir: Path
    state: str
    exit_code: int | None


def _sdk_path(package: Path | None = None, home: Path | None = None) -> str:
    """Directory to put on PYTHONPATH so the child can import the SDK.

    The SDK has no dependencies, so the training environment needs no install:
    the launcher simply makes its own copy importable. From a source tree that
    is the directory above the package. From an installed wheel that directory
    is the launcher's whole site-packages, whose torch or numpy would then be
    imported in place of the training environment's own, so the child is given
    a directory that holds the tracker and nothing else.
    """
    package = package or Path(__file__).resolve().parents[1]
    parent = package.parent
    shared = parent.name in ("site-packages", "dist-packages") or any(parent.glob("*.dist-info"))
    return str(_package_only_dir(package, home) if shared else parent)


def _package_only_dir(package: Path, home: Path | None) -> Path:
    """A directory under the store whose only entry is the tracker's package."""
    from .. import __version__
    from ..paths import cache_dir

    # One directory per installed copy: two environments with different versions must not
    # hand each other's code to their children.
    # and a wheel put back at the same path with the same version (a release rehearsal) must
    # not go on being read from an older copy.
    try:
        stamp = (package / "__init__.py").stat().st_mtime_ns
    except OSError:
        stamp = 0
    tag = hashlib.sha256(f"{package}|{stamp}".encode()).hexdigest()[:12]
    root = cache_dir(home) / "sdk-path" / f"{__version__}-{tag}"
    if (root / package.name / "__init__.py").is_file():
        return root
    private_mkdir(root.parent)
    # Built under a name of its own and moved into place whole, so that a launch starting
    # at the same moment never imports a directory that is still being filled.
    building = Path(tempfile.mkdtemp(prefix=root.name + ".", dir=root.parent))
    link = building / package.name
    try:
        try:
            os.symlink(package, link, target_is_directory=True)
        except OSError:
            # Windows refuses a symbolic link without a privilege. A junction needs none.
            try:
                import _winapi

                _winapi.CreateJunction(str(package), str(link))
            except (ImportError, AttributeError, OSError):
                shutil.copytree(package, link, ignore=shutil.ignore_patterns("__pycache__"))
        try:
            os.rename(building, root)
        except OSError:
            if not (root / package.name / "__init__.py").is_file():
                raise
    finally:
        if building.exists():
            leftover = building / package.name
            # A link is removed as a name and a junction as a directory; which of the two
            # Windows wants differs between Python versions, so both are tried. Neither
            # removes a copy, which is a tree to delete.
            for remove in (os.unlink, os.rmdir):
                try:
                    remove(leftover)
                    break
                except OSError:
                    continue
            shutil.rmtree(building, ignore_errors=True)
    return root


def _script_pid(status_json: Path, child_pid: int) -> int | None:
    """The process id the script's own SDK wrote to the status, or None until it has.

    The supervisor writes its child's id there when it starts the child. Under `pixi run`,
    `conda run` or `uv run` that child is the tool, and the training is a process below
    it: the child's id read back from the status is not the script's, and taken for it
    the memory of a 30 MB wrapper was recorded as the training's (2026-12-21).
    """
    pid = (read_json(status_json, {}) or {}).get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    return None if pid in (child_pid, os.getpid()) else pid


def _hidden_in_output(command: list[str]) -> list[bytes]:
    """Credential values of a command line to replace in captured output, longest first."""
    hidden = set()
    for value in redacted_values(command):
        for form in (value, value.strip("\"'")):  # `key="value"` is printed without the quotes
            if len(form) >= MIN_HIDDEN_CHARS:
                hidden.add(form.encode("utf-8", errors="surrogateescape"))
    return sorted(hidden, key=len, reverse=True)


def _pump(  # noqa: ANN001
    stream, log_path: Path | None, echo_to, tail: list[bytes], hidden=(), cut_paths: bool = False
) -> None:
    """Copy a child stream to a log file, optionally to the console, keeping a short tail.

    Each line is searched for the `hidden` values first, so a credential the
    script prints reaches neither the log, the console nor the failure record.
    With `cut_paths`, which is set when machine details are not to be
    recorded, absolute paths in what is kept are cut to their last part: a
    traceback names every file it passed through. The console still shows
    the output as the script wrote it.
    """
    replacement = REDACTED.encode("ascii")
    with open(log_path, "ab") if log_path is not None else nullcontext() as log:
        for chunk in iter(lambda: stream.readline(), b""):
            for value in hidden:
                if value in chunk:
                    chunk = chunk.replace(value, replacement)
            if log is not None:
                kept = chunk
                if cut_paths:
                    text = chunk.decode("utf-8", errors="surrogateescape")
                    kept = shareable_text(text).encode("utf-8", errors="surrogateescape")
                log.write(kept)
                log.flush()
                tail.append(kept)
                if len(tail) > 60:
                    del tail[:20]
            if echo_to is not None:
                try:
                    echo_to.write(chunk)
                    echo_to.flush()
                except (OSError, ValueError):
                    echo_to = None
    stream.close()


# Runs this process supervised whose writers had not ended when the run did, each with
# the question that says whether they have ended since. The run stays held until then.
_unfinished: dict[str, Callable[[], bool]] = {}


# Where each of those runs is: a key may be the directory's number, which names no path.
_unfinished_at: dict[str, Path] = {}


def _run_key(root: Path) -> str:
    """One name for a run directory, however it was spelt or linked to.

    The directory's number where there is one: on a volume that ignores letter case two
    spellings are one directory and still two strings, whatever the platform folds.
    """
    real = os.path.realpath(root)
    try:
        found = os.stat(real)
    except OSError:
        found = None
    key = f"{found.st_dev}:{found.st_ino}" if found and found.st_ino else os.path.normcase(real)
    if found or key not in _unfinished_at:
        # Where it was last seen: a directory known by its number may have been renamed.
        _unfinished_at[key] = Path(real)
    return key


def _let_go_unstarted(root: Path) -> None:
    """End the claim of a launch that raised before anything of its own could write.

    A queue worker catches the error and lives on, and would otherwise hold a run that
    no process trains. A launch whose late writers are remembered is let go of by them.
    """
    key = _run_key(root)
    if key in _unfinished:
        return
    try:
        status_json = RunPaths(root).status_json
        status = read_for_change(status_json)
        if status.get("supervisor_pid") != os.getpid():
            return
        if status.get("state", "created") in ("created", "running"):
            status.update(
                state="failed",
                ended_at=now(),
                failure={"type": "LaunchError", "message": "the launch did not start"},
            )
        atomic_write_json(status_json, {**status, "supervisor_pid": None})
        # Let go of here and now: where the run is need not be remembered.
        _unfinished_at.pop(key, None)
    except Exception:  # noqa: BLE001 - the error being raised is the one to report
        # Nothing of this launch's writes: let go of at the next launch.
        _unfinished[key] = lambda: True


def _release_finished(only: Path | None = None) -> None:
    """Let go of the runs whose late writers have ended, if the record is still this process's."""
    for key, done in list(_unfinished.items()):
        if only is not None and key != _run_key(only):
            continue
        try:
            if not done():
                continue
            root = _unfinished_at.get(key, Path(key))
            if not root.is_dir():
                # Renamed since: kept, and let go of where it is next seen. Dropping it
                # here left the record naming this process for as long as it lived.
                continue
            status_json = RunPaths(root).status_json
            with run_lock_if_free(root):
                status = read_for_change(status_json)
                if status.get("supervisor_pid") == os.getpid():
                    atomic_write_json(status_json, {**status, "supervisor_pid": None})
        except Exception:  # noqa: BLE001 - asked, and written, again at the next launch
            continue
        _unfinished.pop(key, None)
        _unfinished_at.pop(key, None)


def _held(root: Path, recorded: Any) -> bool:
    """Whether a run that is to be resumed is still another session's.

    The script's process counts until it has ended the run. A supervisor counts for as
    long as it lives, whatever state the script has recorded: it writes the result once
    more when the script exits, and would write it into the new session. This process
    counts too while a writer of a session it supervised is still at work.
    """
    if not isinstance(recorded, dict):
        return False
    if recorded.get("host") not in (None, socket.gethostname()):
        return False
    if recorded.get("supervisor_pid") == os.getpid():
        return _run_key(root) in _unfinished
    keys = (
        ("supervisor_pid",)
        if recorded.get("state") in TERMINAL_STATES
        else ("pid", "supervisor_pid")
    )
    return any(
        recorded.get(key) != os.getpid() and run_process_alive(recorded.get(key), recorded)
        for key in keys
    )


class RunStillRunning(RuntimeError):
    """A run was to be resumed while a process of its last session is still alive."""


class EnvironmentMissing(FileNotFoundError):
    """The environment named for a new run has no interpreter. Its message names no path."""


def launch(request: LaunchRequest) -> LaunchResult:
    """Run the command to completion and return the final state."""
    pending: list[int] = []
    previous = {}

    def received(signum, frame):
        pending.append(signum)

    try:
        if sys.platform != "win32" and threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGTERM, signal.SIGHUP):
                previous[signum] = signal.signal(signum, received)
        if sys.platform == "win32":
            with windows_kill_event(os.getpid(), create=True) as event:
                return _launch(request, pending, event)
        return _launch(request, pending)
    finally:
        for signum, handler in previous.items():
            # None means a handler that was not installed from Python; it
            # cannot be put back from here, so the default is.
            signal.signal(signum, handler if handler is not None else signal.SIG_DFL)


def _launch(request: LaunchRequest, pending: list[int], kill_event=None) -> LaunchResult:
    effective = settings.load()
    capture_settings = effective.section("capture")
    if request.telemetry_interval is not None:
        capture_settings["telemetry_interval"] = request.telemetry_interval
    if agent_mode():
        strict_device = True
    else:
        strict_device = (
            effective.get("run.strict_device")
            if request.strict_device is None
            else request.strict_device
        )
    project = request.project or effective.get("project") or Path.cwd().name
    resuming = request.resume_dir is not None
    root = Path(request.resume_dir) if resuming else runs_dir() / (request.run_id or new_run_id())
    _release_finished()
    effective_backend = request.backend or os.environ.get("TT_BACKEND")
    # Checked before anything is written: a mistyped environment must leave no run behind,
    # and a run being resumed must keep the record of how it ended.
    try:
        build(request.env_spec, request.command, dict(os.environ))
    except FileNotFoundError:
        kind = request.env_spec.kind
        raise EnvironmentMissing(f"the {kind} environment has no Python interpreter") from None
    if resuming:
        # `tt resume` checks this itself. A search that continues after its own process was
        # killed does not, and its candidate may still be training: a second process in the
        # same run directory would write over the first one's metrics and checkpoints.
        _release_finished(root)
        if _held(root, read_json(RunPaths(root).status_json, {})):
            raise RunStillRunning(
                f"run {root.name} is still running; stop it with `tt stop {root.name}` first"
            )
    with launch_lock(root.name, effective_backend):
        try:
            return _launch_locked(
                request,
                pending,
                effective,
                capture_settings,
                strict_device,
                project,
                resuming,
                root,
                kill_event,
            )
        except BaseException:
            _let_go_unstarted(root)
            raise


def _launch_locked(
    request: LaunchRequest,
    pending: list[int],
    effective: settings.Settings,
    capture_settings: dict[str, Any],
    strict_device: bool,
    project: str,
    resuming: bool,
    root: Path,
    kill_event=None,
) -> LaunchResult:
    paths = RunPaths(root)
    paths.ensure()
    settings.register_project(project, effective)
    events = JsonlWriter(paths.events)
    system = JsonlWriter(paths.system)
    # The command as it may be written down. A token or password given as an
    # argument reaches the child process and nothing else: every record of the
    # command line below holds `<redacted>` in its place.
    recorded_command = redact_argv(request.command)
    if not capture_settings["host_details"]:
        recorded_command = shareable_argv(recorded_command)

    if not resuming:
        launch_info = {
            "created": now(),
            "project": request.project,
            "name": request.name,
            "group": request.group,
            "tags": request.tags,
            "question": request.question,
            "prediction": request.prediction,
            "baseline": request.baseline,
            "command": recorded_command,
            "cwd": str(Path.cwd()),
            "backend": request.backend,
            "strict_device": strict_device,
            "environment": request.env_spec.to_dict(),
        }
        if not capture_settings["host_details"]:
            # Without the directory, the environment's location and the paths
            # in the command, this record describes the launch but cannot
            # repeat it. `tt resume` and `tt analyze` read the mark.
            launch_info = {**shareable_launch(launch_info), "relaunchable": False}
        atomic_write_json(paths.launch_json, launch_info)
    # Under the lock a cleanup holds while it reads a run's state and deletes from it.
    with run_lock_if_free(paths.root):
        previous = read_json(paths.status_json, {}) or {}
        if resuming and _held(paths.root, previous):
            # Asked again where the claim is written: another resume may have made its
            # own since the first look, and two scripts must not train into one run.
            raise RunStillRunning(
                f"run {paths.root.name} is still running; stop it with "
                f"`tt stop {paths.root.name}` first"
            )
        if resuming:
            # After the refusal, which must not take away a stop request meant for the
            # session that holds the run, and before the claim: a request that cannot be
            # removed leaves the record as it was, and one made once the claim can be
            # seen is this session's to obey.
            cancel_stop(paths.stop_file)
        atomic_write_json(
            paths.status_json,
            {
                # Not the host an earlier session recorded: with host details off none is
                # written below, and the old name beside this session's process ids would
                # say that the run is another machine's, which nothing here holds.
                **{key: value for key, value in previous.items() if key != "host"},
                # A resumed run is a run that has not started yet. Left at `stopped` or
                # `failed`, a script that died before it reached the SDK would be recorded as
                # the old session ended, and `tt stop` would call the live process already over.
                "state": "created",
                # The old session's process id goes too. With a fresh start time beside it, a
                # program that has since been given that id would pass for this run.
                **(
                    {"ended_at": None, "exit_code": None, "failure": None, "pid": None}
                    if resuming
                    else {}
                ),
                "supervisor_pid": os.getpid(),
                **({"host": socket.gethostname()} if capture_settings["host_details"] else {}),
                "started_at": previous.get("started_at") or now(),
                "session_started_at": now(),
                # The supervisor's own, which the script's later start does not move.
                "supervisor_started_at": now(),
            },
        )
        if resuming:
            events.write({"t": now(), "type": "relaunch", "command": recorded_command})

    env = dict(os.environ)
    env.update(
        TT_RUN_DIR=str(paths.root),
        TT_SUPERVISED="1",
        TT_HOME=str(tt_home().resolve()),
        PYTHONUNBUFFERED="1",
        PYTHONIOENCODING="utf-8",
    )
    env.pop("TT_RESUME_FROM", None)
    if resuming:
        env["TT_RESUME"] = "1"
    else:
        env.pop("TT_RESUME", None)
    if request.backend:
        env["TT_BACKEND"] = request.backend
    # Never inherited: a budget is for the one launch that names it.
    env.pop("TT_EPOCH_BUDGET", None)
    if request.epoch_budget is not None:
        env["TT_EPOCH_BUDGET"] = str(int(request.epoch_budget))
    env["TT_STRICT_DEVICE"] = "1" if strict_device else "0"
    # A script that never calls `tt.init()` has its record written after it
    # ends. By then the working tree may have moved on, so the commit and the
    # uncommitted changes are read now, while they are what the run will use.
    code_at_start = None if resuming else _code_now()

    def could_not_start(reason: str) -> LaunchResult:
        try:
            events.write({"t": now(), "type": "launch_failed", "error": reason})
            atomic_write_json(
                paths.status_json,
                {
                    **read_for_change(paths.status_json),
                    "state": "failed",
                    "ended_at": now(),
                    "exit_code": None,
                    "failure": {"type": "LaunchError", "message": reason},
                },
            )
            _finalize_uninstrumented(
                paths, request, effective, capture_settings, strict_device, code_at_start
            )
        finally:
            # Nothing more is written for this run, whether or not its record could be
            # written. A queue worker launches in its own process and lives on: left
            # recorded, it would hold the failed run for as long as it does.
            try:
                atomic_write_json(
                    paths.status_json,
                    {**read_for_change(paths.status_json), "supervisor_pid": None},
                )
            except OSError:
                pass  # the error that stopped the record is the one to report
        return LaunchResult(paths.run_id, paths.root, "failed", None)

    try:
        argv, env = build(request.env_spec, request.command, env)
    except OSError:
        # The run directory exists by now, so a mistyped environment must end as a failed
        # run with its reason, not as a crash that leaves a run nobody started. The message
        # names the kind of environment and not its path, which is a local directory.
        kind = request.env_spec.kind
        return could_not_start(f"could not start the command: the {kind} environment has no Python")
    try:
        sdk = _sdk_path()
    except OSError as exc:
        # The copy of the SDK the child imports could not be prepared (a cache directory
        # that cannot be written). Nothing was started: the run ends as failed, not held.
        return could_not_start(
            f"could not prepare the tracker for the command: {type(exc).__name__}"
        )
    env["PYTHONPATH"] = os.pathsep.join(p for p in (sdk, env.get("PYTHONPATH", "")) if p)
    # Imported here: `envs` reads the launcher. Only `PATH` is searched, never the
    # working directory, which may be a project that arrived from elsewhere.
    from ..envs.tools import child_path, resolve_command

    try:
        argv[0] = resolve_command(argv[0], child_path(env))
        proc = subprocess.Popen(
            argv,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            # A group of its own keeps Ctrl+C in this console from reaching the
            # child directly, so a stop is always requested through the stop-file.
            **own_process_group(),
        )
    except OSError as exc:
        # The system's own message can name the program by its full path, which
        # for a venv or an explicit interpreter is a local directory. Reports
        # print this record, so it holds the reason and the program's bare name,
        # redacted like the rest of the command line.
        program = prov.bare_name(redact_argv(argv[:1])[0]) or "the command"
        reason = f"could not start {program}: {exc.strerror or type(exc).__name__}"
        return could_not_start(reason)

    pumps: list[threading.Thread] = []
    sampler = None

    def writers_done() -> bool:
        """Whether every thread of the supervisor's that writes into the run has ended.

        A process the script left behind can hold its output open, and a sample can be
        stuck: the thread that copies the one or takes the other may yet write.
        """
        if any(pump.is_alive() for pump in pumps):
            return False
        if sampler is None:
            return True
        ended = getattr(sampler, "ended", None)
        return bool(ended()) if callable(ended) else not getattr(sampler, "lingering", False)

    try:
        # The child's process id goes into the record at once, so that a run whose script never
        # calls the SDK can still be found and ended.
        status = read_for_change(paths.status_json)
        if status.get("pid") in (None, previous.get("pid")):
            status["pid"] = proc.pid
        if not resuming:
            status["started_at"] = now()
        # After the child began, so that its process can be told from a later one with its id.
        status["session_started_at"] = now()
        atomic_write_json(paths.status_json, status)

        record_launch_child(paths.run_id, proc.pid)
        if request.on_started is not None:
            request.on_started()

        out_tail: list[bytes] = []
        err_tail: list[bytes] = []
        hidden = _hidden_in_output(request.command)
        echo_out, echo_err = (
            (sys.stdout.buffer, sys.stderr.buffer) if request.echo else (None, None)
        )
        pumps = [
            threading.Thread(
                target=_pump,
                args=(
                    proc.stdout,
                    paths.stdout if capture_settings["stdout"] else None,
                    echo_out,
                    out_tail,
                    hidden,
                    not capture_settings["host_details"],
                ),
                daemon=True,
            ),
            threading.Thread(
                target=_pump,
                args=(
                    proc.stderr,
                    paths.stderr if capture_settings["stdout"] else None,
                    echo_err,
                    err_tail,
                    hidden,
                    not capture_settings["host_details"],
                ),
                daemon=True,
            ),
        ]
        for pump in pumps:
            pump.start()

        tracked: dict[str, int | None] = {"pid": None}

        def training_pid() -> int | None:
            # Under `pixi run` the direct child is pixi, not Python. The SDK writes
            # its own PID to status.json, which is the one to measure.
            if tracked["pid"] is None:
                tracked["pid"] = _script_pid(paths.status_json, proc.pid)
            return tracked["pid"] or proc.pid

        sampler = None
        if capture_settings["telemetry"]:
            sampler = Sampler(
                system.write, pid=training_pid, interval=capture_settings["telemetry_interval"]
            )
            sampler.start()

        step_stop_seen_at: float | None = None
        forced = False
        interrupts = 0
        while True:
            if kill_event is not None:
                kernel, handle = kill_event
                if kernel.WaitForSingleObject(handle, 0) == 0:
                    pending.extend([signal.SIGTERM, signal.SIGTERM])
            try:
                proc.wait(timeout=0.5)
                if not pending:
                    break
            except subprocess.TimeoutExpired:
                pass
            except KeyboardInterrupt:
                pending.append(signal.SIGINT)
            while pending:
                signum = pending.pop(0)
                events.write(
                    {"t": now(), "type": "stop_signal", "signal": signal.Signals(signum).name}
                )
                interrupts += 1
                if interrupts == 1:
                    request_stop(paths.stop_file, "step")
                    if step_stop_seen_at is None:
                        step_stop_seen_at = time.monotonic()
                    try:
                        print(
                            "\n[tt] stop requested; waiting for the run to finish its step "
                            "(Ctrl+C again to kill it)",
                            file=sys.stderr,
                            flush=True,
                        )
                    except (OSError, ValueError):
                        pass  # the terminal that sent a hang-up is gone; carry on stopping
                else:
                    forced = True
                    kill_process_tree(proc, grace=KILL_GRACE_S)
            # Only step stops start the force-kill timer; epoch stops wait indefinitely.
            if read_stop(paths.stop_file) == "step":
                if step_stop_seen_at is None:
                    step_stop_seen_at = time.monotonic()
            else:
                step_stop_seen_at = None
            if step_stop_seen_at is not None and not forced:
                if time.monotonic() - step_stop_seen_at > request.stop_grace:
                    forced = True
                    events.write({"t": now(), "type": "stop_forced", "after_s": request.stop_grace})
                    kill_process_tree(proc, grace=KILL_GRACE_S)

        for pump in pumps:
            pump.join(timeout=PUMP_JOIN_S)
        if sampler is not None:
            sampler.stop()
        exit_code = proc.returncode

        status = read_for_change(paths.status_json)
        if status.get("supervisor_pid") not in (None, os.getpid()):
            # Another session has taken the run over since this one began. Its record is
            # not this supervisor's to end.
            return LaunchResult(paths.run_id, paths.root, "superseded", exit_code)
        sdk_state = status.get("state")
        stop_seen = read_stop(paths.stop_file) is not None
        failure = status.get("failure")
        if forced:
            state = "stopped"
        elif exit_code == 0:
            if sdk_state in TERMINAL_STATES:
                state = sdk_state
            else:
                state = "stopped" if stop_seen else "finished"
        else:
            state = "stopped" if (sdk_state == "stopped") else "failed"
            if state == "failed" and not failure:
                tail = b"".join(err_tail[-15:]).decode("utf-8", errors="replace").strip()
                failure = {"type": "ExitCode", "message": f"exit code {exit_code}", "stderr": tail}

        peaks = dict(status.get("peaks") or {})
        for key, value in (sampler.peaks if sampler is not None else {}).items():
            peaks[key] = max(peaks.get(key, 0.0), value)

        if state == "failed":
            combined = b"".join(err_tail + out_tail).decode("utf-8", errors="replace")
            match = _OOM.search(combined)
            if match:
                events.write(
                    {
                        "t": now(),
                        "type": "oom",
                        "matched": match.group(0),
                        "peak_vram_mb": peaks.get("proc/vram_mb") or peaks.get("gpu/vram_used_mb"),
                    }
                )

        status.update(
            state=state,
            exit_code=exit_code,
            ended_at=status.get("ended_at") or now(),
            failure=failure if state == "failed" else None,
            forced_stop=forced or None,
            peaks=peaks,
        )
        atomic_write_json(paths.status_json, status)
        _finalize_uninstrumented(
            paths, request, effective, capture_settings, strict_device, code_at_start
        )
        held = not writers_done()
        if not held:
            # The last write: nothing more is written for this run, and the record says so.
            # A queue worker lives on to its next job, and would otherwise hold this one.
            # While something of the supervisor's may yet write, the run stays held.
            try:
                atomic_write_json(
                    paths.status_json,
                    {**read_for_change(paths.status_json), "supervisor_pid": None},
                )
            except PermissionError:
                held = True  # another program has the file; how the run ended is recorded
        if held:
            # Asked again at this process's next launch, and before this run is resumed.
            _unfinished[_run_key(paths.root)] = writers_done
        return LaunchResult(paths.run_id, paths.root, state, exit_code)
    except BaseException as exc:
        # Held from here: if ending the process or its pumps fails in its turn, the run
        # is still not let go of while something of the supervisor's may write.
        _unfinished[_run_key(paths.root)] = writers_done
        kill_process_tree(proc, grace=KILL_GRACE_S)
        proc.wait()
        for pump in pumps:
            if pump.ident is not None:
                pump.join(timeout=PUMP_JOIN_S)
        if sampler is not None:
            # Still sampling if the error came before the ordinary stop: it would go on
            # writing telemetry into a run that had been let go of.
            try:
                sampler.stop()
            except Exception:  # noqa: BLE001 - the error being handled is the one raised
                sampler.lingering = True
        # Asked once: the record and the list of runs to let go of later must agree.
        all_ended = writers_done()
        if all_ended:
            _unfinished.pop(_run_key(paths.root), None)
        atomic_write_json(
            paths.status_json,
            {
                **read_for_change(paths.status_json),
                "state": "failed",
                "ended_at": now(),
                "exit_code": proc.returncode,
                "failure": {"type": type(exc).__name__, "message": "supervision failed"},
                # As at the end of a run that went well: let go of only when nothing of
                # the supervisor's can still write.
                **({"supervisor_pid": None} if all_ended else {}),
            },
        )
        raise
    finally:
        if proc.returncode is None:
            kill_process_tree(proc, grace=KILL_GRACE_S)
            proc.wait()


def _code_now() -> tuple[dict[str, Any], str | None] | None:
    """Keep the launcher's report when a run ends before tt.init()."""
    try:
        code, patch = prov.capture_code()
    except Exception:  # noqa: BLE001 - provenance is best effort and never stops a launch
        return None
    code.pop("root", None)
    return code, patch


def _finalize_uninstrumented(
    paths: RunPaths,
    request: LaunchRequest,
    effective: settings.Settings | None = None,
    capture_settings: dict[str, Any] | None = None,
    strict_device: bool | None = None,
    code_at_start: tuple[dict[str, Any], str | None] | None = None,
) -> None:
    """Give a run that never called `tt.init()` a complete record anyway."""
    if paths.run_json.is_file():
        return
    effective = effective or settings.load()
    capture_settings = capture_settings or effective.section("capture")
    launch_info = read_json(paths.launch_json, {}) or {}
    # The run is named after its program, and the program is recorded as it
    # may be written down: never a credential typed in its place.
    recorded_command = redact_argv(request.command)
    if not capture_settings["host_details"]:
        recorded_command = shareable_argv(recorded_command)
    atomic_write_json(
        paths.run_json,
        {
            "schema_version": SCHEMA_VERSION,
            "id": paths.run_id,
            "name": request.name or f"{Path(recorded_command[0]).stem}-{paths.run_id[-4:]}",
            "project": request.project or effective.get("project") or Path.cwd().name,
            "group": request.group,
            "tags": request.tags,
            "created": launch_info.get("created") or now(),
            "question": request.question,
            "prediction": request.prediction,
            "baseline": request.baseline,
            "instrumented": False,
            "launcher": True,
        },
    )
    if not paths.config_json.is_file():
        atomic_write_json(paths.config_json, {})
    if not paths.provenance_json.is_file():
        provenance, patch = prov.capture(effective=effective)
        if code_at_start is not None:
            provenance["code"], patch = code_at_start
            if not capture_settings["git_patch"]:
                patch = None
        provenance["settings"]["capture"] = capture_settings
        if strict_device is not None:
            provenance["settings"]["run"]["strict_device"] = strict_device
        provenance["command"] = {
            "argv": recorded_command,
            "entry": None,
            "cwd_in_repo": None,
        }
        # The package list describes the launcher, not the training
        # environment, which was never inspected.
        spec = request.env_spec.to_dict()
        provenance["environment"] = {
            "kind": request.env_spec.kind,
            # The name of a venv directory or interpreter, never the path to it.
            "name": prov.bare_name(request.env_spec.name) or prov.bare_name(request.env_spec.path),
            "launched_as": prov.launched_as(spec),
            "inspected": False,
        }
        # The paths themselves are local details, like the rest of that block.
        if "local" in provenance:
            provenance["local"]["launched_as"] = spec
        atomic_write_json(paths.provenance_json, provenance)
        if patch:
            from .._util import atomic_write_text

            atomic_write_text(paths.artifacts_dir / "dirty.patch", patch)
