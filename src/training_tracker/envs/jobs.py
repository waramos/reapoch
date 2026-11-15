"""Jobs: creating an environment for the dashboard, one at a time. Standard library only.

A job is a plan being carried out by `run_plan` in a thread of its own. The
dashboard starts one, watches its steps and its log, and may cancel it. Only
one job runs at a time. A job that is cancelled, or that passes the time
limit, is stopped together with every process it started.

Jobs are kept in memory, the last `MAX_JOBS` of them. The log of each is a
file, `<store>/envs/.jobs/<id>.log`, because a package manager prints a great
deal. A job is not part of any run, so nothing about it is ever exported.
"""

from __future__ import annotations

import os
import re
import secrets
import threading
import time
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import settings
from .._util import now, private_mkdir
from ..paths import ensure_store
from . import model, registry
from .model import BACKENDS, Request, Step
from .planner import step_dict
from .runner import StepResult, run_plan

# What `_new_id` makes. An id that arrives in a URL is matched against this
# before a job is looked for, and an id is matched again before it names a file.
JOB_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}")
# How many jobs are remembered. The logs of older ones are deleted.
MAX_JOBS = 20
# How much of a log one call returns.
MAX_LOG_LINES = 500
MAX_LINE_CHARS = 2000
# A log may not fill the disk: output past this size is not kept.
MAX_LOG_BYTES = 64 * 1024 * 1024
_LOG_FULL = b"(the log is full; what was printed after this is not kept)\n"
# The states of a job that has not ended.
ACTIVE = ("queued", "running")
# How long cancelling waits for the job's processes to be gone before it answers.
CANCEL_WAIT_S = 5.0
# The settings files a `write` step can name (see `runner._write`).
_SETTINGS_FILES = (settings.GLOBAL_FILE, settings.LOCAL_FILE)


class Busy(RuntimeError):
    """A job was not started because another one is running."""


@dataclass
class _Job:
    id: str
    request: Request
    steps: tuple[Step, ...]
    log_path: Path
    created: float
    state: str = "queued"  # then "running", then "done", "failed", "cancelled" or "timeout"
    results: list[StepResult] = field(default_factory=list)
    current_step: int | None = None  # the step in progress
    started: float | None = None
    ended: float | None = None
    error: str | None = None
    registered: str | None = None  # the backend, once the settings were written
    # Where each line of the log starts in its file, so a line is found by its number.
    line_starts: list[int] = field(default_factory=list)
    log_bytes: int = 0
    log_file: Any = None  # open for as long as the job runs
    log_full: bool = False  # nothing more is written: the size limit, or a disk error
    cancel: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


# --- the one setting a job may write ----------------------------------------------------


def _same_file(a: str | Path, b: str | Path) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _environments_set(text: str | None) -> Any:
    """The `backends.environments` table that a registration step's line of TOML sets."""
    try:
        table = tomllib.loads(text or "")
    except tomllib.TOMLDecodeError:
        return None
    backends = table.get("backends")
    if set(table) != {"backends"} or not isinstance(backends, dict) or len(backends) != 1:
        return None
    return backends.get("environments")


def settings_write_problem(request: Request, steps: Sequence[Step]) -> str | None:
    """Why this plan must not run as a dashboard job, or None if it may.

    A job may change one setting only: `backends.environments.BACKEND`, in the
    user's own global settings file, as its last step, pointing at the
    environment this same job creates. Validation and `plan` already make it
    so for a request from the dashboard. It is looked at once more here, where
    the plan is about to run, so that the rule holds whatever built the plan.
    """
    writes = [
        step
        for step in steps
        if step.kind == "write" and Path(str(step.path)).name in _SETTINGS_FILES
    ]
    if not writes:
        return None
    register = request.register
    entry = registry.entry_for(request.tool, request.location, request.platform)
    allowed = (
        len(writes) == 1
        and writes[0] is steps[-1]
        and register is not None
        and register.backend in BACKENDS
        and _same_file(str(writes[0].path), settings.global_config_path())
        and _environments_set(writes[0].text) == {register.backend: entry}
    )
    if allowed:
        return None
    return (
        "a job started from the dashboard may change one setting only: the environment of "
        "one backend, in the global settings file, for the environment the job creates"
    )


# --- the log ----------------------------------------------------------------------------


def _shown(line: str) -> str:
    """A line as it goes into the log: one line, and what a terminal would have left of it.

    A program that redraws a line, such as a progress bar, prints a carriage
    return and the line again. Only the last drawing is kept.
    """
    return line.replace("\n", " ").rstrip("\r").rpartition("\r")[2]


def _read_lines(path: Path, begin: int, end: int) -> list[str]:
    """The lines of a log between two positions in its file, each cut to a length."""
    try:
        with open(path, "rb") as handle:
            handle.seek(begin)
            data = handle.read(end - begin)
    except OSError:
        return []
    text = data.decode("utf-8", errors="replace")
    return [line[:MAX_LINE_CHARS] for line in text.split("\n")[:-1]]


class JobManager:
    """The jobs of one server. Safe to call from any thread."""

    def __init__(self, store: Path) -> None:
        self._store = Path(store)
        self._dir = self._store / "envs" / ".jobs"
        self._lock = threading.Lock()
        self._jobs: dict[str, _Job] = {}  # oldest first

    # --- starting and running ---------------------------------------------------------

    def start(self, request: Request, steps: Sequence[Step]) -> dict[str, Any]:
        """Start carrying out a plan and return the job.

        Raises Busy if a job is running, ValueError if the plan would write a
        setting that a job may not write, and OSError if the log cannot be
        created. Nothing has been started when it raises.
        """
        problem = settings_write_problem(request, steps)
        if problem:
            raise ValueError(problem)
        with self._lock:
            if any(job.state in ACTIVE for job in self._jobs.values()):
                raise Busy("another environment job is running")
            job = self._new_job(request, steps)
            self._jobs[job.id] = job
            self._forget_old_jobs()
            job.thread = threading.Thread(
                target=self._run, args=(job,), name=f"tt-env-job-{job.id}", daemon=True
            )
            try:
                job.thread.start()
            except RuntimeError:
                # No thread could be started. The job is kept, as failed, so that
                # it does not stand in the way of the next one for ever.
                job.state, job.error, job.ended = "failed", "the job could not be started", now()
                job.log_file.close()
                job.log_file = None
            return self._view(job)

    def _log_path(self, job_id: str) -> Path:
        """The log file of a job. The only place where a job id becomes part of a path."""
        if not JOB_ID.fullmatch(job_id):
            raise ValueError("not a job id")
        return self._dir / f"{job_id}.log"

    def _new_id(self) -> str:
        """`YYYYMMDD-HHMMSS-xxxxxx`: made here, never taken from a request."""
        while True:
            job_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
            if job_id not in self._jobs and not os.path.lexists(self._log_path(job_id)):
                return job_id

    def _new_job(self, request: Request, steps: Sequence[Step]) -> _Job:
        ensure_store(self._store)
        private_mkdir(self._dir)
        job_id = self._new_id()
        job = _Job(job_id, request, tuple(steps), self._log_path(job_id), now())
        job.results = [StepResult() for _ in steps]
        # A new file, never one that is there already. Closed when the job ends.
        job.log_file = open(job.log_path, "xb")  # noqa: SIM115
        return job

    def _forget_old_jobs(self) -> None:
        """Keep the last `MAX_JOBS` jobs, and no log file of a job that is not kept."""
        while len(self._jobs) > MAX_JOBS:
            del self._jobs[next(iter(self._jobs))]
        try:
            names = [entry.name for entry in os.scandir(self._dir)]
        except OSError:
            return
        for name in names:
            job_id, _, suffix = name.rpartition(".")
            if suffix != "log" or not JOB_ID.fullmatch(job_id) or job_id in self._jobs:
                continue
            try:
                os.unlink(self._log_path(job_id))
            except OSError:
                pass  # in use, or gone already: tried again when the next job starts

    def _run(self, job: _Job) -> None:
        """The body of a job's thread: carry out the plan and record how it went."""
        with self._lock:
            job.state, job.started = "running", now()
        try:
            result = run_plan(
                job.steps,
                lambda line: self._write(job, line),
                cancel=job.cancel,
                # The one constant that holds the limit, read when the job starts.
                timeout=model.TIMEOUT_S,
                on_step=lambda index, state, code: self._step(job, index, state, code),
                store=self._store,
            )
            state, error, registered = result.state, result.error, result.registered
        except Exception as exc:  # noqa: BLE001 - a job always reaches an end state
            state, error, registered = "failed", f"the job stopped: {type(exc).__name__}", None
        with self._lock:
            job.state, job.error, job.registered = state, error, registered
            job.current_step, job.ended = None, now()
            log_file, job.log_file = job.log_file, None
        try:
            log_file.close()
        except OSError:
            pass

    def _step(self, job: _Job, index: int, state: str, exit_code: int | None) -> None:
        with self._lock:
            job.results[index] = StepResult(state, exit_code)
            if state == "running":
                job.current_step = index

    def _write(self, job: _Job, line: str) -> None:
        """Add one line to a job's log.

        Called by the job's thread and by the thread that reads a command's
        output, so every change is made under the lock.
        """
        data = (_shown(line) + "\n").encode("utf-8", errors="replace")
        with self._lock:
            if job.log_file is None or job.log_full:
                return  # output that arrives after the end, or a log that takes no more
            if job.log_bytes + len(data) > MAX_LOG_BYTES:
                data, job.log_full = _LOG_FULL, True
            try:
                job.log_file.write(data)
                job.log_file.flush()
            except OSError:
                job.log_full = True  # the disk is full, say: what is there stays readable
                return
            job.line_starts.append(job.log_bytes)
            job.log_bytes += len(data)

    # --- looking and stopping -----------------------------------------------------------

    def _find(self, job_id: Any) -> _Job | None:
        if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
            return None
        return self._jobs.get(job_id)

    def _view(self, job: _Job) -> dict[str, Any]:
        """A job in the shape the dashboard is sent."""
        steps = [
            {**step_dict(step), "state": result.state, "exit_code": result.exit_code}
            for step, result in zip(job.steps, job.results, strict=True)
        ]
        return {
            "id": job.id,
            "state": job.state,
            "request": job.request.as_dict(),
            "location": job.request.location,
            "steps": steps,
            "current_step": job.current_step,
            "created": job.created,
            "started": job.started,
            "ended": job.ended,
            "error": job.error,
            "registered": {"backend": job.registered} if job.registered else None,
            "log_lines": len(job.line_starts),
        }

    def get(self, job_id: Any) -> dict[str, Any] | None:
        """One job, or None if there is none with this id."""
        with self._lock:
            job = self._find(job_id)
            return self._view(job) if job else None

    def list_jobs(self) -> list[dict[str, Any]]:
        """Every remembered job, newest first."""
        with self._lock:
            return [self._view(job) for job in reversed(self._jobs.values())]

    def log(self, job_id: Any, after: int = 0) -> dict[str, Any] | None:
        """Lines of a job's log after line `after`, at most `MAX_LOG_LINES` of them.

        Returns `{"lines", "next", "done"}`. `next` is the number to ask with
        the next time. `done` says that the job has ended and that its last
        line has been handed out. None if there is no job with this id.
        """
        with self._lock:
            job = self._find(job_id)
            if job is None:
                return None
            total = len(job.line_starts)
            first = min(max(after, 0), total)
            last = min(first + MAX_LOG_LINES, total)
            begin = job.line_starts[first] if first < total else job.log_bytes
            end = job.line_starts[last] if last < total else job.log_bytes
            ended = job.state not in ACTIVE
            path = job.log_path
        return {
            "lines": _read_lines(path, begin, end),
            "next": last,
            "done": ended and last == total,
        }

    def cancel(self, job_id: Any, wait: float = CANCEL_WAIT_S) -> dict[str, Any] | None:
        """Stop a job with everything it started. None if there is no job with this id.

        Waits a moment for the job to end, so that the answer usually shows it
        as cancelled. A job that has ended already is returned as it is.
        """
        with self._lock:
            job = self._find(job_id)
            if job is None:
                return None
            thread = job.thread if job.state in ACTIVE else None
            if thread is not None:
                job.cancel.set()
        if thread is not None:
            thread.join(timeout=wait)
        return self.get(job_id)

    def close(self, wait: float = 15.0) -> None:
        """Stop the job that is running, if there is one. Called when the server stops."""
        with self._lock:
            running = [job for job in self._jobs.values() if job.state in ACTIVE]
            for job in running:
                job.cancel.set()
        for job in running:
            if job.thread is not None:
                job.thread.join(timeout=wait)
