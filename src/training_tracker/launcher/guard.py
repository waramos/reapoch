"""Guardrails enforced by the CLI and launcher, mainly in agent mode.

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path

from .._util import atomic_write_json, now, pid_alive, private_mkdir, read_json, when_free
from ..paths import runs_dir
from ..store.layout import RunPaths, launch_lock_path
from ..store.reader import run_process_alive
from ..store.trash import _try_lock, _unlock

# Exit code when an agent-mode guardrail refuses a command (missing --yes,
# missing sweep/queue budget, or GPU launch lock held by another run).
AGENT_REFUSAL_CODE = 8

# A lock file that cannot be read yet is treated as held while it is this new,
# matching the queue worker lock.
_UNREADABLE_LOCK_GRACE_S = 60.0


# Conditional confirmations are described in docs/agents.md. Every parser leaf belongs here.
NEEDS_YES = frozenset(
    {
        "rm",
        "restore",
        "gc",
        "models-rm",
        "queue clear",
        "queue rm",
        "env remove",
        "env create",
        "project new",
        "import",
        "export",
        "config set",
        "region set",
        "config unset",
        "config init",
        "config trust",
        "config untrust",
        "analyze",
        "doctor",
        "stop",
        "remote add",
        "remote rm",
        "pull",
        "serve",
        "agent install",
    }
)

NO_YES = frozenset(
    {
        "logs",
        "metrics",
        "status",
        "wait",
        "run",
        "resume",
        "ls",
        "show",
        "compare",
        "validate",
        "tag",
        "home",
        "reindex",
        "report",
        "log-entry",
        "agent path",
        "agent template",
        "config show",
        "config path",
        "config get",
        "config validate",
        "demo",
        "energy",
        "price",
        "grid",
        "region",
        "region list",
        "region show",
        "env tools",
        "env list",
        "env check",
        "storage",
        "diagnose",
        "queue add",
        "queue ls",
        "queue run",
        "queue stop",
        "sweep",
        "promote",
        "models",
        "trace",
        "verify",
        "repro",
        "analyses",
        "preflight",
        "remote ls",
    }
)


class LaunchLockedError(RuntimeError):
    """Another non-CPU run already holds the machine-wide launch lock."""


def agent_mode() -> bool:
    """True when `TT_AGENT` is set to anything other than an empty string or `'0'`."""
    value = os.environ.get("TT_AGENT", "")
    return bool(value) and value != "0"


def require_yes(args: argparse.Namespace, command: str, would_do: str) -> bool:
    """In agent mode, refuse without `--yes` and print what would have happened."""
    if not agent_mode() or getattr(args, "yes", False):
        return True
    print(
        f"{command}: refused in agent mode without --yes; would {would_do}. Pass --yes to proceed.",
        file=sys.stderr,
    )
    return False


def require_budget(max_runs: int | None, max_minutes: float | None, command: str) -> bool:
    """In agent mode, require `--max-runs` or `--max-minutes` before starting runs."""
    if not agent_mode() or max_runs is not None or max_minutes is not None:
        return True
    print(
        f"{command}: refused in agent mode without a budget; pass --max-runs N or --max-minutes M.",
        file=sys.stderr,
    )
    return False


def _lock_holder_alive(info: dict, host: str) -> bool:
    """True when the process recorded in a lock file is still the live owner."""
    if info.get("host") != host:
        return False
    pid = info.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or not pid_alive(pid):
        return False
    started = info.get("started")
    if isinstance(started, (int, float)):
        # Check start time so a recycled PID from a dead process is recognised as stale.
        return run_process_alive(pid, {"started_at": started})
    return True


@contextmanager
def _lock_changes(*, wait: bool = False) -> Iterator[None]:
    """Serialise stale takeover and release so neither can delete a new owner's lock."""
    path = launch_lock_path().with_suffix(".mutex")
    private_mkdir(path.parent)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        deadline = time.monotonic() + (5.0 if wait else 0.0)
        taken = _try_lock(fd)
        while taken is False and time.monotonic() < deadline:
            time.sleep(0.01)
            taken = _try_lock(fd)
        if taken is not True:
            info = read_json(launch_lock_path(), {})
            holder = info.get("run_id", "unknown") if isinstance(info, dict) else "unknown"
            raise LaunchLockedError(f"launch lock is being updated (run {holder}); try again")
        try:
            yield
        finally:
            _unlock(fd)
    finally:
        os.close(fd)


def _run_still_alive(info: dict, host: str) -> bool:
    if _lock_holder_alive(info, host):
        return True
    if info.get("host") == host and run_process_alive(
        info.get("child_pid"), {"started_at": info.get("child_started")}
    ):
        return True
    run_id = info.get("run_id")
    if info.get("host") != host or not isinstance(run_id, str) or Path(run_id).name != run_id:
        return False
    status = read_json(RunPaths(runs_dir() / run_id).status_json, {})
    # The supervisor may have died while its training child is still running.
    return (
        isinstance(status, dict)
        and status.get("host") in (None, host)
        and run_process_alive(status.get("pid"), status)
    )


def _acquire_launch_lock(run_id: str, backend: str | None) -> Path:
    with _lock_changes():
        return _create_launch_lock(run_id, backend)


def _create_launch_lock(run_id: str, backend: str | None) -> Path:
    path = launch_lock_path()
    private_mkdir(path.parent)
    host = socket.gethostname()
    payload = (
        json.dumps(
            {
                "run_id": run_id,
                "pid": os.getpid(),
                "host": host,
                "started": now(),
                "backend": backend,
            }
        )
        + "\n"
    )
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".launch-")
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
                info = read_json(path, {}) or {}
                if isinstance(info, dict) and _run_still_alive(info, host):
                    holder = info.get("run_id") or f"pid {info.get('pid')}"
                    target = backend or "auto"
                    raise LaunchLockedError(
                        f"cannot launch on backend {target!r} in agent mode: "
                        f"run {holder} holds the launch lock ({path})"
                    ) from None
                try:
                    pid = info.get("pid") if isinstance(info, dict) else None
                    readable = isinstance(info, dict) and isinstance(pid, int)
                    if not readable and now() - path.stat().st_mtime < _UNREADABLE_LOCK_GRACE_S:
                        raise LaunchLockedError(
                            f"the launch lock {path} is new and cannot be read yet; "
                            "another launch may be starting. Try again in a minute"
                        ) from None
                    path.unlink()  # stale: its process died
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    raise LaunchLockedError(
                        f"cannot take over the stale launch lock {path}: {exc}"
                    ) from exc
        raise LaunchLockedError(f"could not acquire the launch lock {path}")
    finally:
        temporary.unlink(missing_ok=True)


def record_launch_child(run_id: str, pid: int) -> None:
    """Keep a live child protected even if its supervisor dies before the SDK starts."""
    if not agent_mode():
        return
    path = launch_lock_path()
    info = read_json(path, {})
    if not isinstance(info, dict) or info.get("pid") != os.getpid() or info.get("run_id") != run_id:
        return
    with _lock_changes(wait=True):
        atomic_write_json(path, {**info, "child_pid": pid, "child_started": now()})


@contextmanager
def launch_lock(run_id: str, backend: str | None) -> Iterator[None]:
    """Hold the machine-wide launch lock in agent mode for any non-CPU launch."""
    effective = backend or os.environ.get("TT_BACKEND")
    if not agent_mode() or effective == "cpu":
        with nullcontext():
            yield
        return
    lock = _acquire_launch_lock(run_id, effective)
    try:
        yield
    finally:
        with _lock_changes(wait=True):
            info = read_json(lock, {})
            if (
                isinstance(info, dict)
                and info.get("pid") == os.getpid()
                and info.get("run_id") == run_id
            ):
                when_free(lock.unlink, True)  # another launch may be reading whose it is
