"""A job queue for one GPU: jobs wait on disk and a worker runs them one at a time.

Each job is one JSON file in `queue_dir()`. The worker is an ordinary foreground
process (`tt queue run`); there is no daemon. Standard library only.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import os
import random
import socket
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .. import settings
from .._util import atomic_write_json, new_run_id, now, private_mkdir, read_json, when_free
from ..paths import ensure_store, queue_dir, runs_dir
from ..sdk.config import redact, redact_argv
from ..store.control import request_stop as request_run_stop
from ..store.layout import TERMINAL_STATES as RUN_TERMINAL_STATES
from ..store.layout import RunPaths
from ..store.reader import process_started, run_process_alive
from ..store.shareable import shareable_argv, shareable_launch
from ..store.trash import _try_lock, _unlock
from .guard import LaunchLockedError
from .supervisor import LaunchRequest, launch

TERMINAL_STATES = frozenset({"done", "failed", "stopped", "cancelled"})

# A run's final state maps to the job's final state.
_JOB_STATE = {"finished": "done", "failed": "failed", "stopped": "stopped"}

_last_created = 0.0


# --- job files -------------------------------------------------------------


def _job_path(job_id: str) -> Path:
    return queue_dir() / f"{job_id}.json"


def without_credentials(job: dict[str, Any]) -> dict[str, Any]:
    """Copy of a job whose command line, and sweep values, hold no credential values.

    This is the form to show or send. The job file of a waiting job keeps the
    real command, because the worker has to run it.
    """
    shown = dict(job)
    request = job.get("request")
    if isinstance(request, dict) and isinstance(request.get("command"), list):
        shown["request"] = {**request, "command": redact_argv(request["command"])}
    sweep = job.get("sweep")
    if isinstance(sweep, dict) and isinstance(sweep.get("params"), dict):
        shown["sweep"] = {**sweep, "params": redact(sweep["params"])}
    return shown


def _save(job: dict[str, Any]) -> None:
    """Write the job file. Only a waiting job is stored with its real command.

    The worker reads the command when it takes the job. From then on, and in
    every final state (done, failed, stopped, cancelled), nothing reads it
    from the file again, so the file holds the redacted form only. The job
    passed in is updated too, so callers see what was stored.
    """
    if job.get("state") != "queued":
        job.update(without_credentials(job))
        if not settings.load().get("capture.host_details"):
            # The worker has read these; from here on they are only a record.
            job.pop("cwd", None)
            if isinstance(job.get("request"), dict):
                request = dict(job["request"])
                request["command"] = shareable_argv(request.get("command"))
                for key in ("environment", "env_spec"):
                    if key in request:
                        request[key] = shareable_launch({"environment": request[key]})[
                            "environment"
                        ]
                job["request"] = request
    atomic_write_json(_job_path(job["id"]), job)


def _sort_key(job: dict[str, Any]) -> tuple[float, str]:
    return (float(job.get("created") or 0.0), str(job["id"]))


def _finite(value: Any) -> bool:
    """Whether this is a number a time can be: a whole number too large for a float is not,
    and asking `math.isfinite` about one raises."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def add(
    request: LaunchRequest, cwd: Path | None = None, sweep: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Write a new queued job and return it."""
    global _last_created
    # Job files hold command lines, so the queue is as private as the runs.
    ensure_store()
    private_mkdir(queue_dir())
    job_id = new_run_id()
    while _job_path(job_id).exists():
        job_id = new_run_id()
    # Strictly increasing within this process, so jobs added in the same
    # second keep their insertion order whatever their random id suffixes are.
    created = max(now(), _last_created + 1e-6)
    _last_created = created
    job = {
        "id": job_id,
        "created": created,
        "state": "queued",
        "request": request.to_dict(),
        "cwd": str(Path(cwd if cwd is not None else Path.cwd()).absolute()),
        "run_id": None,
        "run_state": None,
        "exit_code": None,
        "started_at": None,
        "ended_at": None,
        "sweep": sweep,
    }
    _save(job)
    return job


def list_jobs(states: set[str] | None = None) -> list[dict[str, Any]]:
    """Jobs oldest first. Unreadable or half-written files are skipped.

    A job whose time is not a number is listed with its time unknown, and sorted as a job
    without one: it can still be run or cancelled.
    """
    jobs = []
    try:
        files = list(queue_dir().glob("*.json"))
    except OSError:
        return []
    for path in files:
        job = read_json(path)
        if not isinstance(job, dict) or "id" not in job or "state" not in job:
            continue
        if states is not None and job["state"] not in states:
            continue
        if not _finite(job.get("created")):
            # Text or NaN here stopped the whole list: sorting and showing it both raised.
            job["created"] = None
        jobs.append(job)
    jobs.sort(key=_sort_key)
    return jobs


def get(job_ref: str) -> dict[str, Any]:
    """A job by exact id or by a unique id suffix."""
    jobs = list_jobs()
    for job in jobs:
        if job["id"] == job_ref:
            return job
    matches = [job for job in jobs if job_ref and job["id"].endswith(job_ref)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise LookupError(f"no queued job matches {job_ref!r}")
    ids = ", ".join(job["id"] for job in matches)
    raise LookupError(f"{job_ref!r} matches several jobs: {ids}")


def cancel(job_ref: str) -> dict[str, Any]:
    """Cancel a queued job."""
    job = get(job_ref)
    if job["state"] == "running":
        raise ValueError(
            f"job {job['id']} is running and cannot be cancelled; "
            f"use `tt stop {job.get('run_id') or '<run_id>'}` instead"
        )
    if job["state"] != "queued":
        raise ValueError(f"job {job['id']} is already {job['state']}")
    job["state"] = "cancelled"
    job["ended_at"] = now()
    _save(job)
    return job


def clear() -> int:
    """Delete the records of finished jobs; returns how many."""
    removed = 0
    for job in list_jobs(set(TERMINAL_STATES)):
        try:
            _job_path(job["id"]).unlink()
            removed += 1
        except OSError:
            continue
    return removed


def _stop_path() -> Path:
    return queue_dir() / "stop"


def request_stop() -> None:
    """Ask the worker to exit once its current job ends."""
    ensure_store()
    private_mkdir(queue_dir())
    _stop_path().touch()


# --- worker ----------------------------------------------------------------


def _lock_path() -> Path:
    return queue_dir() / "worker.lock"


# A lock file that cannot be read is treated as held while it is this new.
_UNREADABLE_LOCK_GRACE_S = 60.0


@contextmanager
def _lock_changes() -> Iterator[None]:
    """Serialise taking over a stale lock and releasing one, as the launch lock does.

    Without it two workers that both find a stale lock can each remove what they take for
    it: the second removes the first one's new lock, and both run.
    """
    path = _lock_path().with_suffix(".mutex")
    private_mkdir(path.parent)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        deadline = time.monotonic() + 5.0
        taken = _try_lock(fd)
        while taken is False and time.monotonic() < deadline:
            time.sleep(0.01)
            taken = _try_lock(fd)
        if taken is False:
            raise RuntimeError("the worker lock is being changed by another worker; try again")
        try:
            yield
        finally:
            if taken:
                _unlock(fd)
    finally:
        os.close(fd)


def _holder_alive(info: Any, host: str) -> bool:
    """Whether the worker a lock file names is still that process, not a later one with its id."""
    if not isinstance(info, dict) or info.get("host") != host:
        return False
    return run_process_alive(info.get("pid"), {"started_at": info.get("started")})


def _acquire_lock() -> Path:
    path = _lock_path()
    private_mkdir(path.parent)
    host = socket.gethostname()
    payload = json.dumps({"pid": os.getpid(), "host": host, "started": now()}) + "\n"
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".worker-")
    temporary = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
        for _ in range(5):
            try:
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    raise
                except OSError:
                    # Exclusive creation still excludes peers on filesystems without links.
                    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                        handle.write(payload)
                return path
            except FileExistsError:
                with _lock_changes():
                    info = read_json(path, {}) or {}
                    pid = info.get("pid") if isinstance(info, dict) else None
                    if _holder_alive(info, host):
                        raise RuntimeError(
                            f"a queue worker is already running (pid {pid})"
                        ) from None
                    try:
                        readable = isinstance(info, dict) and isinstance(pid, int)
                        age = now() - path.stat().st_mtime
                        if not readable and age < _UNREADABLE_LOCK_GRACE_S:
                            # Its owner may be between creating the file and writing
                            # it. Empty is not the same as abandoned.
                            raise RuntimeError(
                                f"the worker lock {path} is new and cannot be read yet; "
                                "another worker may be starting. Try again in a minute"
                            ) from None
                        path.unlink()  # stale: its worker is gone
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        raise RuntimeError(
                            f"cannot take over the stale worker lock {path}: {exc}"
                        ) from exc
        raise RuntimeError(f"could not acquire the worker lock {path}")
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def worker_lock() -> Iterator[None]:
    """Hold the queue worker's lock, so that nothing else trains on this machine meanwhile.

    A search holds it while it runs its candidates: `tt queue run` then refuses to start,
    and so does a second search. Raises RuntimeError when a worker already has it.
    """
    lock = _acquire_lock()
    try:
        yield
    finally:
        _release_lock(lock)


def _release_lock(lock: Path) -> None:
    """Remove the worker lock if it is still this process's own.

    If this worker's lock was taken over, the file is another worker's now.
    """
    try:
        with _lock_changes():
            info = read_json(lock, {})
            mine = isinstance(info, dict) and info.get("pid") == os.getpid()
            if mine and info.get("host") == socket.gethostname():
                when_free(lock.unlink, True)
    except (RuntimeError, OSError):
        pass


def _ids(status: dict[str, Any]) -> list[int]:
    return [
        pid
        for pid in (status.get("pid"), status.get("supervisor_pid"))
        if isinstance(pid, int) and not isinstance(pid, bool)
    ]


def _still_its_own(pid: int, status: dict[str, Any], ended: bool) -> bool:
    """Whether a live process holds the queue for the run that recorded its id.

    A run that is over must not hold the queue for a program that was later given the id.
    So for a run in a final state the process has to be told to be the run's own: its
    start can be read, and the record has a start of this session to hold it against.
    """
    if not run_process_alive(pid, status):
        return False
    if not ended:
        return True
    session = status.get("session_started_at")
    first = None if status.get("resumes") else status.get("started_at")
    told = any(
        isinstance(stamp, (int, float)) and not isinstance(stamp, bool)
        for stamp in (session, first)
    )
    return told and process_started(pid) is not None


def _recover_crashed() -> None:
    """Jobs still `running` belong to a worker that died; this worker holds the lock."""
    running = list_jobs({"running"})
    for job in running:
        run_id = job.get("run_id")
        if not isinstance(run_id, str) or Path(run_id).name != run_id:
            continue
        status = read_json(runs_dir() / run_id / "status.json", {})
        if not isinstance(status, dict):
            continue
        # A final state the launcher wrote, with the exit code it saw, is a process that
        # ended. One the script wrote itself (`finish()`) is not: the script may go on
        # working, or hang as it closes, on the GPU the next job would be given.
        ended = status.get("state") in RUN_TERMINAL_STATES
        if ended and status.get("exit_code") is not None:
            continue
        if status.get("host") in (None, socket.gethostname()):
            # By the process's start as well as its id: after a restart of the machine the
            # id may belong to anything, and `tt stop` would rightly refuse to touch it.
            alive = [p for p in _ids(status) if _still_its_own(p, status, ended)]
            if alive:
                if ended:
                    # `tt stop` asks a script that no longer listens, and `--kill` sends
                    # nothing to a run that reached a final state.
                    raise RuntimeError(
                        f"run {run_id} was started by a worker that is gone. Its script "
                        f"recorded that it {status.get('state')}, and its process (id "
                        f"{alive[0]}) is still alive. `tt stop` does not end a run "
                        "that has recorded its end: wait for the process, or end it "
                        "yourself, then start the worker again"
                    )
                raise RuntimeError(
                    f"run {run_id} was started by a worker that is gone, and its training "
                    f"process is still alive. Stop it with `tt stop {run_id}` or wait for "
                    "it to end, then start the worker again"
                )
    for job in running:
        job["state"] = "failed"
        job["note"] = "worker exited while this job was running"
        job["ended_at"] = job.get("ended_at") or now()
        _save(job)


def _run_job(
    job: dict[str, Any],
    echo: bool,
    *,
    deadline: float | None = None,
    max_minutes_hit: threading.Event | None = None,
) -> dict[str, Any]:
    run_id = new_run_id()
    # Taken before the file is rewritten: saving a running job replaces the
    # command in it with the redacted form, and this is the one to execute.
    recorded_request = job.get("request")
    cwd = job["cwd"]
    # Saving a running job also drops its directory and local paths when host details are
    # not kept. A job that has to wait again needs all of it back.
    waiting = copy.deepcopy(job)
    job["state"] = "running"
    job["started_at"] = now()
    job["run_id"] = run_id
    _save(job)  # before launching, so the dashboard can link the job to its run
    previous = os.getcwd()
    timer: threading.Timer | None = None
    if deadline is not None:
        stop_file = RunPaths(runs_dir() / run_id).stop_file

        def _hit_budget() -> None:
            if max_minutes_hit is not None:
                max_minutes_hit.set()
            request_run_stop(stop_file, "step")

        timer = threading.Timer(max(0.0, deadline - time.monotonic()), _hit_budget)
        timer.daemon = True
    try:
        request = LaunchRequest.from_dict(recorded_request)
        request.echo = echo
        request.run_id = run_id
        if timer is not None:

            def started() -> None:
                timer.interval = max(0.0, deadline - time.monotonic())
                timer.start()

            request.on_started = started
        os.chdir(cwd)
        result = launch(request)
        job["run_id"] = result.run_id
        job["run_state"] = result.state
        job["exit_code"] = result.exit_code
        job["state"] = _JOB_STATE.get(result.state, "failed")
    except LaunchLockedError:
        job.clear()
        job.update(waiting, state="queued", started_at=None, run_id=None)
        _save(job)
        raise
    except Exception as exc:  # one bad job must not stop the queue
        job["state"] = "failed"
        job["note"] = f"{type(exc).__name__}: {exc}"
    finally:
        if timer is not None:
            timer.cancel()
        try:
            os.chdir(previous)
        except OSError:
            pass
    job["ended_at"] = now()
    _save(job)
    return job


def run_worker(
    keep_alive: float = 0.0,
    max_jobs: int | None = None,
    echo: bool = True,
    poll: float = 1.0,
    on_start: Callable[[dict[str, Any], int], None] | None = None,
    *,
    max_runs: int | None = None,
    max_minutes: float | None = None,
    on_limit: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run queued jobs one at a time, oldest first; returns the jobs it ran.

    `on_start(job, remaining)` is called just before each job starts, where
    `remaining` is the number of other jobs still queued.
    """
    lock = _acquire_lock()
    ran: list[dict[str, Any]] = []
    deadline = time.monotonic() + max_minutes * 60.0 if max_minutes is not None else None
    max_minutes_hit = threading.Event()
    try:
        _recover_crashed()
        idle_since: float | None = None
        while True:
            if _stop_path().exists():
                when_free(_stop_path().unlink, True)  # `tt queue stop` may still have it open
                break
            if max_jobs is not None and len(ran) >= max_jobs:
                break
            if max_runs is not None and len(ran) >= max_runs:
                if on_limit is not None:
                    on_limit("max_runs")
                break
            if deadline is not None and (max_minutes_hit.is_set() or time.monotonic() >= deadline):
                if on_limit is not None:
                    on_limit("max_minutes")
                break
            queued = list_jobs({"queued"})
            if not queued:
                if keep_alive <= 0:
                    break
                if idle_since is None:
                    idle_since = time.monotonic()
                remaining = keep_alive - (time.monotonic() - idle_since)
                if deadline is not None:
                    remaining = min(remaining, max(0.0, deadline - time.monotonic()))
                if remaining <= 0:
                    if deadline is not None and time.monotonic() >= deadline:
                        if on_limit is not None:
                            on_limit("max_minutes")
                    break
                time.sleep(min(poll, remaining))
                continue
            idle_since = None
            job = queued[0]
            if on_start is not None:
                on_start(job, len(queued) - 1)
            ran.append(_run_job(job, echo, deadline=deadline, max_minutes_hit=max_minutes_hit))
            if max_minutes_hit.is_set() or (deadline is not None and time.monotonic() >= deadline):
                if on_limit is not None:
                    on_limit("max_minutes")
                break
            if job.get("run_state") == "stopped":
                break  # a human stopped it; do not start the next one
    finally:
        _release_lock(lock)
    return ran


# --- sweeps ----------------------------------------------------------------


def expand_grid(
    grid: dict[str, list[str]], random_count: int | None = None, seed: int = 0
) -> list[dict[str, str]]:
    """Every combination of the grid, last key varying fastest.

    With `random_count`, a seeded sample of that many distinct combinations.
    """
    keys = list(grid)
    sizes = [len(grid[key]) for key in keys]
    total = 1
    for size in sizes:
        total *= size
    if random_count is None or random_count >= total:
        return [dict(zip(keys, values, strict=True)) for values in _product(grid, keys)]
    picks = sorted(random.Random(seed).sample(range(total), max(random_count, 0)))
    combos = []
    for index in picks:
        chosen = {}
        for key, size in zip(reversed(keys), reversed(sizes), strict=True):
            index, position = divmod(index, size)
            chosen[key] = grid[key][position]
        combos.append({key: chosen[key] for key in keys})
    return combos


def _product(grid: dict[str, list[str]], keys: list[str]) -> itertools.product:
    return itertools.product(*(grid[key] for key in keys))


def parse_grid_argument(text: str) -> tuple[str, list[str]]:
    """`lr=1e-3,3e-4` -> ("lr", ["1e-3", "3e-4"]). Commas inside [] do not split."""
    key, sep, rest = text.partition("=")
    key = key.strip()
    if not sep or not key:
        raise ValueError(f"expected KEY=V1,V2,..., got {text!r}")
    values: list[str] = []
    depth = 0
    current: list[str] = []
    for char in rest:
        if char == "[":
            depth += 1
        elif char == "]":
            depth = max(depth - 1, 0)
        if char == "," and depth == 0:
            values.append("".join(current))
            current = []
        else:
            current.append(char)
    values.append("".join(current))
    if any(value == "" for value in values):
        raise ValueError(f"empty value in {text!r}: expected KEY=V1,V2,...")
    return key, values
