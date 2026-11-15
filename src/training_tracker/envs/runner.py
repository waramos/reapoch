"""Carrying out a plan, one step after the other. Standard library only.

`run_plan` does nothing that is not a step of the plan it is given, with one
exception: the empty directory its commands are started in, which it makes in
the store and removes again (see `work_directory`). It can be called from any
thread: the dashboard runs a job in one, and stops it by setting an event.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import settings
from .._util import kill_process_tree, own_process_group, private_mkdir
from ..launcher import config_cli
from ..paths import ensure_store, tt_home
from . import registry
from .model import REGISTRY_FILE, Step
from .planner import bare_name, command_text
from .tools import batch_file_problem

Log = Callable[[str], None]
# Called when a step starts and when it ends: (index, state, exit code).
OnStep = Callable[[int, str, int | None], None]

# How often a running command is looked at for the cancel event and the time limit.
_POLL_S = 0.2
# The directory in the store, under `envs`, that holds the working directories of plans.
WORK_DIRECTORY = ".work"


@dataclass
class StepResult:
    state: str = "pending"  # "pending", "running", "done", "failed" or "skipped"
    exit_code: int | None = None


@dataclass
class PlanResult:
    """How a plan went."""

    state: str  # "done", "failed", "cancelled" or "timeout"
    steps: list[StepResult] = field(default_factory=list)
    error: str | None = None  # one sentence, when the state is not "done"
    registered: str | None = None  # the backend, once the settings were written

    @property
    def ok(self) -> bool:
        return self.state == "done"


class Stopped(Exception):
    """A command was stopped before it ended: `state` is `cancelled` or `timeout`."""

    def __init__(self, state: str) -> None:
        super().__init__(state)
        self.state = state


def _pump(stream: Any, log: Log) -> None:
    """Hand a child's output to the log line by line, until the child closes it."""
    for raw in iter(stream.readline, b""):
        try:
            log(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
        except Exception:  # noqa: BLE001 - a log that fails must not block the child
            pass
    stream.close()


def run_command(
    argv: Sequence[str],
    log: Log,
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    cancel: threading.Event | None = None,
    deadline: float | None = None,
) -> int:
    """Start one program from an argument list, never a shell, and wait for it.

    Every line it prints, on either stream, goes to `log`. Returns the exit
    code. Raises Stopped if the cancel event is set or `deadline` (a value of
    `time.monotonic()`) passes; the program and everything it started are
    stopped first. Raises OSError if it cannot be started, and ValueError if it
    must not be (see `batch_file_problem`).
    """
    problem = batch_file_problem(argv)
    if problem:
        raise ValueError(problem)
    proc = subprocess.Popen(
        list(argv),
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        **own_process_group(),
    )
    pump = threading.Thread(target=_pump, args=(proc.stdout, log), daemon=True)
    pump.start()
    try:
        while True:
            try:
                return proc.wait(timeout=_POLL_S)
            except subprocess.TimeoutExpired:
                pass
            if cancel is not None and cancel.is_set():
                raise Stopped("cancelled")
            if deadline is not None and time.monotonic() > deadline:
                raise Stopped("timeout")
    finally:
        # Also reached on Ctrl+C: nothing started here outlives this function.
        kill_process_tree(proc)
        pump.join(timeout=5.0)


def work_directory(store: Path | None = None) -> Path:
    """A new, empty directory in the store for the commands of one plan to start in.

    A program reads files in the directory it starts in without being asked
    to. Python run with `-m` imports a module from there before its own
    library, pip takes a requirement named like an archive for a file there,
    uv reads a `uv.toml` there and in the directories above, and cmd.exe
    looks there first for a program that a batch file names. The directory
    `tt` was typed in and the place an environment goes may both hold files
    that arrived from elsewhere, so no command is started in either.
    """
    store = Path(os.path.realpath(tt_home() if store is None else store))
    ensure_store(store)
    base = store / "envs" / WORK_DIRECTORY
    private_mkdir(base)
    return Path(tempfile.mkdtemp(prefix="plan-", dir=base))


def _run(
    step: Step, cwd: str, log: Log, cancel: threading.Event | None, deadline: float | None
) -> int:
    """Carry out a `run` step with the environment variables of this process."""
    env = dict(os.environ)
    # So that Python tools write each line as it happens, in an encoding known here.
    env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    return run_command(step.argv, log, cwd=cwd, env=env, cancel=cancel, deadline=deadline)


def _mkdir(path: Path) -> None:
    """Create a directory. Inside the store it is private, like the rest of the store."""
    store = Path(os.path.realpath(tt_home()))
    if Path(os.path.realpath(path)).is_relative_to(store):
        ensure_store(store)
        private_mkdir(path)
    else:
        path.mkdir(parents=True, exist_ok=True)


def _register(path: Path, text: str) -> str:
    """Write the one setting a registration step holds. Returns the backend's name."""
    table = tomllib.loads(text).get("backends")
    table = table.get("environments") if isinstance(table, dict) else None
    if not isinstance(table, dict) or len(table) != 1:
        raise ValueError("a registration must set exactly one backends.environments entry")
    ((backend, value),) = table.items()
    key = f"backends.environments.{backend}"
    clean, problem = settings.validate_value(key, value)
    if problem:
        raise ValueError(problem)
    layer = "local" if path.name == settings.LOCAL_FILE else "global"
    config_cli.write_setting(layer, path, key, clean)
    return backend


def _write(step: Step) -> str | None:
    """Carry out a `write` step. Returns the backend when it was a registration.

    Three kinds of file, told apart by name. The registry and a settings file
    are shared with other entries, so the step's text is added to them. Every
    other file is new and is written whole; one that exists is never replaced.
    """
    path, text = Path(str(step.path)), step.text or ""
    if path.name == REGISTRY_FILE:
        records = json.loads(text)
        if not isinstance(records, dict) or len(records) != 1:
            raise ValueError("a registry step must hold exactly one environment")
        ((name, record),) = records.items()
        registry.add(name, record, path)
        return None
    if path.name in (settings.GLOBAL_FILE, settings.LOCAL_FILE):
        return _register(path, text)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return None


def _reason(exc: BaseException) -> str:
    if isinstance(exc, FileExistsError):
        return "the file is there already and is not replaced"
    if isinstance(exc, OSError):
        return exc.strerror or type(exc).__name__
    return str(exc) or type(exc).__name__


def run_plan(
    steps: Sequence[Step],
    log: Log,
    *,
    cancel: threading.Event | None = None,
    timeout: float | None = None,
    on_step: OnStep | None = None,
    store: Path | None = None,
) -> PlanResult:
    """Carry out the steps in order and stop at the first that fails.

    `log` gets every line: one naming each step, the command of a `run` step,
    and the output of the command as it is printed. `cancel`, once set, stops
    the command that is running, with everything it started, and ends the plan
    as `cancelled`. `timeout` is a limit in seconds for the whole plan; past it
    the plan ends as `timeout` in the same way. `on_step` is told each step's
    state as it changes. Steps after a failure are `skipped`.

    The commands start in an empty directory made for this plan in `store`
    (default: the store in effect) and removed when the plan has ended.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    result = PlanResult("done", [StepResult() for _ in steps])
    platform = "win32" if os.name == "nt" else "posix"
    work: list[Path] = []  # made when the first command needs it

    def started_in(step: Step) -> str:
        if step.cwd is not None:
            return step.cwd
        if not work:
            work.append(work_directory(store))
        return str(work[0])

    def say(line: str) -> None:
        try:
            log(line)
        except Exception:  # noqa: BLE001 - a log that fails must not stop the plan
            pass

    def mark(index: int, state: str, exit_code: int | None = None) -> None:
        result.steps[index] = StepResult(state, exit_code)
        if on_step is not None:
            on_step(index, state, exit_code)

    def carry_out(index: int, step: Step) -> None:
        if result.state != "done":
            mark(index, "skipped")
            return
        if cancel is not None and cancel.is_set():
            result.state, result.error = "cancelled", "cancelled before this step started"
            mark(index, "skipped")
            return
        mark(index, "running")
        say(f"== {step.label}")
        exit_code = None
        try:
            if step.kind == "run":
                say("$ " + command_text(step.argv, platform))
                exit_code = _run(step, started_in(step), say, cancel, deadline)
                if exit_code != 0:
                    program = bare_name(step.argv[0])
                    raise RuntimeError(f"{program} ended with exit code {exit_code}")
            elif step.kind == "mkdir":
                _mkdir(Path(str(step.path)))
            elif step.kind == "write":
                result.registered = _write(step) or result.registered
            else:
                raise ValueError(f"unknown kind of step {step.kind!r}")
        except Stopped as stopped:
            result.state = stopped.state
            result.error = (
                "cancelled" if stopped.state == "cancelled" else "stopped at the time limit"
            )
        except (OSError, ValueError, RuntimeError) as exc:
            result.state, result.error = "failed", f"{step.label}: {_reason(exc)}"
        if result.state == "done":
            mark(index, "done", exit_code)
        else:
            say(f"!! {result.error}")
            mark(index, "failed", exit_code)

    try:
        for index, step in enumerate(steps):
            carry_out(index, step)
    finally:
        # Also reached on Ctrl+C. A directory that cannot be removed yet is empty and stays.
        for directory in work:
            shutil.rmtree(directory, ignore_errors=True)
    return result
