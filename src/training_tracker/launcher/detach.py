"""Start a supervised run in a background process that outlives the terminal.

`tt run --detach` starts a second copy of `tt run` with a few internal options
and waits for it to say that the run exists or that it could not start. The
copy is the ordinary supervisor, so a detached run is the same run as a
foreground one; only the process around it differs. That is safe because the
copy gets its own session (see `detached_process`), reads nothing from the
terminal and writes its `[tt]` lines to `supervisor.log` in the run directory,
so there is nothing left that a closing terminal could break.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .._util import (
    detached_process,
    kill_process_tree,
    private_mkdir,
    read_json,
)
from ..paths import ensure_store

# Seconds the foreground command waits to hear that the run has started.
START_TIMEOUT_S = 60.0

SUPERVISOR_LOG = "supervisor.log"

# Seconds a cancelled supervisor gets to end the training process below it. A
# training process that ignores SIGTERM costs the supervisor its own ten seconds
# of grace first.
END_SUPERVISOR_S = 30.0


class DetachError(Exception):
    """The background supervisor could not start the run."""

    def __init__(self, message: str, *, kind: str | None = None) -> None:
        super().__init__(message)
        self.kind = kind


def report(handshake: Path, info: dict[str, Any]) -> None:
    """Tell the waiting foreground command how the start went. Written once, atomically."""
    if handshake.exists():
        return
    temporary = None
    try:
        # The parent owns the directory; a late report must never recreate it.
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=handshake.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            json.dump(info, handle)
            handle.write("\n")
        os.replace(temporary, handshake)
    except FileNotFoundError:
        return
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _log_tail(log: Path, lines: int = 5) -> str:
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.strip().splitlines()[-lines:])


def end_supervisor(proc: subprocess.Popen, timeout: float = END_SUPERVISOR_S) -> None:
    """End the background supervisor and the training process below it.

    The training process has a session of its own, so killing the supervisor's
    group would leave it running with nobody watching it. On POSIX the
    supervisor is asked to stop instead, the way a second Ctrl+C asks a
    foreground run: it ends the training process and its group, then itself.
    The signal is repeated until it is heard, since the supervisor treats the
    second one as the order to stop waiting. Whatever is left after `timeout`
    seconds is killed by group. On Windows `taskkill /T` ends the whole tree.
    """
    if proc.poll() is None and sys.platform != "win32":
        deadline = time.monotonic() + timeout
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                os.kill(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                break
            end = min(deadline, time.monotonic() + 1.0)
            while proc.poll() is None and time.monotonic() < end:
                time.sleep(0.05)
    kill_process_tree(proc, grace=5.0)


def spawn(child_args: list[str], run_dir: Path, timeout: float | None = None) -> dict[str, Any]:
    """Start `tt run` with `child_args` in the background and wait for its first word.

    `child_args` follows the word `run` and names the handshake file with
    `--detached`, which is what the child reports through. Returns the child's
    report (`run_id`, `supervisor_pid`) or raises `DetachError`. When it raises,
    no background process is left running, and the run directory is removed
    unless the run left a record of a failed launch, which the error then names.
    """
    timeout = START_TIMEOUT_S if timeout is None else timeout
    scratch = Path(tempfile.mkdtemp(prefix="tt-detach-"))
    proc = None
    try:
        handshake = scratch / "started.json"
        log = run_dir / SUPERVISOR_LOG
        # The store's helpers create a first store owner-only.
        if run_dir.parent.name == "runs":
            ensure_store(run_dir.parent.parent)
        private_mkdir(run_dir)
        with open(log, "ab") as log_file:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "training_tracker.launcher.cli",
                    "run",
                    "--detached",
                    str(handshake),
                    *child_args,
                ],
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=log_file,
                env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
                **detached_process(),
            )
        deadline = time.monotonic() + timeout
        while True:
            info = read_json(handshake, None)
            if info is not None:
                break
            if proc.poll() is not None:
                # It may have written its word just before it ended.
                info = read_json(handshake, None)
                if info is None:
                    tail = _log_tail(log)
                    raise DetachError(
                        f"the background supervisor ended with exit code {proc.returncode} "
                        "before the run started" + (f":\n{tail}" if tail else "")
                    )
                break
            if time.monotonic() >= deadline:
                tail = _log_tail(log)
                raise DetachError(
                    f"the run did not start within {timeout:g} seconds, so it was cancelled"
                    + (f":\n{tail}" if tail else "")
                )
            time.sleep(0.05)
        if "error" in info:
            raise DetachError(str(info["error"]), kind=info.get("kind"))
        return info
    except BaseException as exc:
        if proc is not None:
            end_supervisor(proc)
        # Only a failed launch is a record worth keeping; a directory that holds
        # a log, or a run that was cancelled or never got past "created", is not.
        status = read_json(run_dir / "status.json", None) or {}
        if proc is not None and proc.poll() is None:
            pass  # something is still running below it: leave its files alone
        elif status.get("state") == "failed":
            if isinstance(exc, DetachError):
                exc.args = (
                    f"{exc}\n(the failed launch is recorded as run {run_dir.name}; "
                    f"the supervisor's messages are in {log})",
                )
        else:
            shutil.rmtree(run_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
