"""`tt pull`: copy run directories from a remote store into the local one.

A pull runs `agent.py` on the remote side (see `transport.py`) and applies
the tar stream it returns. What comes back is untrusted, as an imported
bundle is: names are checked part by part before anything is written,
nothing outside `RUN_ID/` lands anywhere, a link is never followed, and
nothing a pulled run recorded is executed here.

A pulled run is marked the way an imported one is: `launch.json` loses the
environment, working directory and command it recorded, gains
`"imported": true` and `"pulled_from"`, and `status.json` loses the remote
process ids and host name. A local run, or a run that came from elsewhere,
is never overwritten by a pull.

What has been copied, file by file, is kept beside the store in
`remotes/<name>.json`, so the next pull asks only for what is new. Nothing is
appended to a pulled run's own event or annotation files here: their remote
copies keep growing, and a local line would break the next append.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .._util import (
    atomic_write_json,
    is_link,
    kill_process_tree,
    own_process_group,
    private_mkdir,
    program_on_path,
    read_json,
    when_free,
)
from ..paths import ensure_store, runs_dir
from ..store.bundle import _unsafe_path
from ..store.layout import valid_run_id
from ..store.shareable import LOCAL_STATUS_KEYS
from ..store.trash import store_lock_if_free
from .agent import LEFT_MEMBER, NEVER_SENT
from .transport import Remote

AGENT_SOURCE = (Path(__file__).with_name("agent.py")).read_text(encoding="utf-8")

# Limits on one pull. The remote side is another machine's files.
MAX_PULL_BYTES = 512 * 1024**2
MAX_FILE_BYTES = 256 * 1024**2
MAX_MEMBERS = 50_000
PULL_TIMEOUT_S = 300.0
# What the transport may hand back in all: the files a pull may bring, and room for the
# archive's own headers and padding.
MAX_RESPONSE_BYTES = MAX_PULL_BYTES + MAX_PULL_BYTES // 8 + 16 * 1024**2
MAX_STDERR_BYTES = 4 * 1024**2


class PullError(RuntimeError):
    """The remote could not be reached, or what it sent was refused."""


def _state_path(home: Path, remote: Remote) -> Path:
    key = remote.name or "url-" + hashlib.sha256(remote.label().encode()).hexdigest()[:12]
    return home / "remotes" / f"{key}.json"


def _load_state(path: Path, remote: Remote) -> dict[str, Any]:
    state = read_json(path)
    if not isinstance(state, dict) or state.get("label") != remote.label():
        # A remote that now points elsewhere starts afresh; its runs stay as they are.
        state = {"label": remote.label(), "runs": {}}
    runs = state.get("runs")
    state["runs"] = runs if isinstance(runs, dict) else {}
    return state


def _mark_launch(data: bytes, remote: Remote) -> bytes:
    """`launch.json` as a pulled run keeps it: readable, never runnable here."""
    try:
        launch = json.loads(data)
    except ValueError:
        launch = {}
    if not isinstance(launch, dict):
        launch = {}
    launch.pop("environment", None)
    launch.pop("cwd", None)
    command = launch.pop("command", None)
    if command is not None:
        launch["recorded_command"] = command
    launch["imported"] = True
    # The remote's name, never its URL: host names and paths stay out of what
    # the dashboard and exports show.
    launch["pulled_from"] = remote.name or remote.kind
    return (json.dumps(launch, indent=2) + "\n").encode("utf-8")


def _strip_status(data: bytes) -> bytes:
    """Process ids and a host name from another machine mean nothing here."""
    try:
        status = json.loads(data)
    except ValueError:
        return data
    if not isinstance(status, dict):
        return data
    kept = {k: v for k, v in status.items() if k not in LOCAL_STATUS_KEYS}
    return (json.dumps(kept, indent=2) + "\n").encode("utf-8")


def _target(run_dir: Path, parts: list[str]) -> Path:
    """Where a member lands, after checking that no directory on the way is a link."""
    target = run_dir.joinpath(*parts)
    for place in [run_dir, *list(target.parents)[: len(parts) - 1], target]:
        try:
            found = os.lstat(place)
        except OSError:
            continue  # not there yet: made here, as a plain directory or file
        # A junction on Windows redirects as a symbolic link does, and is not one.
        if is_link(found):
            raise PullError(f"refused: {place} is a link")
    return target


def _header(member: tarfile.TarInfo, key: str) -> int:
    try:
        value = int(member.pax_headers.get(key, ""))
    except ValueError:
        raise PullError(f"refused: {member.name!r} has no usable {key}") from None
    if value < 0:
        raise PullError(f"refused: {member.name!r} has a negative {key}")
    return value


def _left_count(source: Any) -> dict[str, int]:
    """The agent's count of checkpoint files left behind; nothing usable means none."""
    try:
        data = json.loads(source.read(1024)) if source is not None else {}
        files, size, big = int(data["files"]), int(data["bytes"]), int(data.get("too_big", 0))
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
        return {}
    out = {"files": files, "bytes": size} if files > 0 and size >= 0 else {}
    if big > 0:
        out["too_big"] = big
    return out


# Files a pull rewrites before they are stored: the remote's command and process ids.
_REWRITTEN = ("launch.json", "status.json")
# The shape of a short name Windows generates beside a long one: up to six characters, a
# tilde and a digit.
_SHORT_NAME = re.compile(r"^[^.~]{1,6}~\d", re.ASCII)


_SKIPPED_MARK = "tt-pull-skipped: "


def _skipped(stderr: bytes, excluded: set[str]) -> dict[str, list[list[Any]]]:
    """The files the remote said it left out: `{run: [[path, size], ...]}`.

    They are too large for a pull, or have a name `_unsafe_path` refuses.

    The line comes from the remote machine, so each entry is checked like a member's name
    before it is shown: it is only ever printed, never opened.
    """
    out: dict[str, list[list[Any]]] = {}
    for line in stderr.decode("utf-8", "replace").splitlines():
        if not line.startswith(_SKIPPED_MARK):
            continue
        try:
            entries = json.loads(line[len(_SKIPPED_MARK) :])
        except (ValueError, RecursionError):
            continue
        for entry in entries if isinstance(entries, list) else []:
            if not (isinstance(entry, list) and len(entry) == 2 and isinstance(entry[0], str)):
                continue
            name, size = entry
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                continue
            run, _, rel = name.partition("/")
            parts = rel.split("/")
            if not valid_run_id(run) or run in excluded:
                continue
            if not rel.isprintable():  # left out for that, so it is still named
                rel = ascii(rel)[1:-1]
            if any(part in ("", ".", "..") for part in parts):
                continue
            out.setdefault(run, []).append([rel, size])
    return out


_MORE_MARK = "tt-pull-more: "


def _more(stderr: bytes, excluded: set[str]) -> str | None:
    """The run at which the remote stopped because one pull brings no more, or None.

    Like a skipped name it comes from the remote machine, and is only ever printed.
    """
    for line in stderr.decode("utf-8", "replace").splitlines():
        if not line.startswith(_MORE_MARK):
            continue
        try:
            run = json.loads(line[len(_MORE_MARK) :])
        except (ValueError, RecursionError):
            continue
        if isinstance(run, str) and valid_run_id(run) and run not in excluded:
            return run
    return None


def _apply(
    archive: tarfile.TarFile,
    home: Path,
    remote: Remote,
    state: dict,
    excluded: set[str],
    *,
    wanted: set[str] | None = None,
    checkpoints: bool = True,
    left_behind: dict[str, int] | None = None,
) -> dict[str, dict[str, Any]]:
    root = runs_dir(home)
    changed: dict[str, dict[str, Any]] = {}
    count = total = 0
    for member in archive:
        count += 1
        if count > MAX_MEMBERS:
            raise PullError(f"refused: more than {MAX_MEMBERS} files in one pull")
        # The agent's count comes after the files, which may fill the limit: it is not one
        # of them. A larger one falls through and is refused as a file of no run.
        if member.name == LEFT_MEMBER and member.isreg() and member.size <= 1024:
            if left_behind is not None:
                left_behind.update(_left_count(archive.extractfile(member)))
            continue
        # The request told the remote how much to send, which runs, and whether checkpoints.
        # A remote that sends more than was asked is not believed.
        total += max(member.size, 0)
        if total > MAX_PULL_BYTES:
            raise PullError("refused: more bytes than one pull may bring")
        if not member.isreg():
            raise PullError(f"refused: {member.name!r} is not a regular file")
        if "\\" in member.name or "\x00" in member.name:
            raise PullError(f"refused: unsafe name {member.name!r}")
        run, *parts = member.name.split("/")
        if not valid_run_id(run) or run in excluded:
            raise PullError(f"refused: {member.name!r} is not a run this pull may write")
        if not parts or _unsafe_path(parts) or parts[0] in NEVER_SENT:
            raise PullError(f"refused: unsafe path {member.name!r}")
        if wanted and run not in wanted:
            raise PullError(f"refused: {member.name!r} is not a run this pull asked for")
        if (
            not checkpoints
            and len(parts) > 1
            and parts[0].casefold() == "checkpoints"
            and not parts[-1].casefold().endswith(".jsonl")
        ):
            raise PullError(f"refused: {member.name!r} is a checkpoint, and none was asked for")
        # On Windows and on a default macOS volume `LAUNCH.JSON` and `Control/` are the same
        # files as the names checked here. A member that differs from a guarded name only in
        # letter case would land on it unmarked, so it is refused on every system.
        folded = [part.casefold() for part in parts]
        if folded[0] in NEVER_SENT or ("/".join(folded) in _REWRITTEN and folded != parts):
            raise PullError(f"refused: unsafe path {member.name!r}")
        # Windows also answers to a generated short name such as `LAUNCH~1.JSO`.
        if any(_SHORT_NAME.match(part) for part in parts):
            raise PullError(f"refused: unsafe path {member.name!r}")
        offset, size, mtime = (_header(member, f"tt.{k}") for k in ("offset", "size", "mtime_ns"))
        # These two are rewritten whole on arrival. An appended piece would go in as sent,
        # after the mark, and could close the object and open another.
        if offset and "/".join(parts) in _REWRITTEN:
            raise PullError(f"refused: {member.name!r} is never sent in pieces")
        if offset > size or member.size != size - offset or member.size > MAX_FILE_BYTES:
            raise PullError(f"refused: {member.name!r} does not add up")
        source = archive.extractfile(member)
        data = source.read() if source is not None else b""
        if len(data) != member.size:
            raise PullError(f"refused: {member.name!r} is truncated")

        rel = "/".join(parts)
        run_dir = root / run
        # Links are looked for before anything is written: a run directory that is a link
        # would otherwise get its mark, through the link, ahead of being refused.
        target = _target(run_dir, parts)
        launch = _target(run_dir, ["launch.json"])
        private_mkdir(run_dir)
        if not launch.exists():
            # Marked before its first file lands: a pull that stops part of the way through
            # must not leave a run that reads as one started here.
            launch.write_bytes(_mark_launch(b"{}", remote))
        private_mkdir(target.parent)
        known = state["runs"].setdefault(run, {})
        if offset:
            have = target.stat().st_size if target.is_file() else -1
            if have != offset or (known.get(rel) or [None])[0] != offset:
                known.pop(rel, None)  # out of step: the whole file comes next time
                # Said, so that this pull is not taken for a whole copy of the run.
                changed.setdefault(run, {"files": 0, "bytes": 0})["more"] = True
                continue
            with open(target, "ab") as handle:
                handle.write(data)
        else:
            try:
                if rel == "launch.json":
                    data = _mark_launch(data, remote)
                elif rel == "status.json":
                    data = _strip_status(data)
            except RecursionError:
                # JSON nested deeper than this Python reads or writes, which another reader may
                # read: kept as sent, it would show that reader the remote's command or host.
                raise PullError(
                    f"refused: {member.name!r} is nested too deeply to rewrite"
                ) from None
            temporary = target.with_name(target.name + ".tt-pull")
            # Whatever an earlier pull left under this name goes first, and the file is then
            # made new: written in place, a link there would carry the bytes to the file it
            # names, and a second name for another file would empty that file.
            temporary.unlink(missing_ok=True)
            with open(temporary, "xb") as handle:
                handle.write(data)
            # The dashboard may have the file open, which Windows takes as a reason to refuse.
            try:
                when_free(os.replace, temporary, target)
            except PermissionError as exc:
                # Not noted as pulled, so the next pull brings it again.
                raise PullError(
                    f"{member.name!r} could not be replaced here ({exc.strerror}); "
                    "another program may have it open"
                ) from None
        known[rel] = [size, mtime]
        entry = changed.setdefault(run, {"files": 0, "bytes": 0})
        entry["files"] += 1
        entry["bytes"] += len(data)
    for run in changed:
        launch = root / run / "launch.json"
        if not launch.exists():
            # Until the remote's own launch.json arrives, the run is marked anyway.
            launch.write_bytes(_mark_launch(b"{}", remote))
    return changed


def _run(command: list[str], **options: Any) -> subprocess.CompletedProcess:
    """Start the transport's program, found on `PATH` and never in the working directory."""
    program = program_on_path(command[0]) if not os.path.dirname(command[0]) else command[0]
    if program is None:
        raise FileNotFoundError(2, "not found on PATH", command[0])
    proc = subprocess.Popen(
        [program, *command[1:]],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        # ssh starts helpers of its own. They hold the pipes open, so stopping the transport
        # means stopping all of them.
        **own_process_group(),
    )
    out, err = bytearray(), bytearray()
    too_much, dropped = threading.Event(), threading.Event()

    def feed() -> None:
        try:
            proc.stdin.write(options.get("input") or b"")
        except OSError:
            pass  # it ended without reading its request; its exit code says so
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    def take_answer() -> None:
        while chunk := proc.stdout.read1(65536):
            if len(out) + len(chunk) > MAX_RESPONSE_BYTES:
                # The remote is not trusted. What it sends is counted as it arrives, not
                # after all of it is in memory.
                too_much.set()
                return
            out.extend(chunk)

    def take_messages() -> None:
        while chunk := proc.stderr.read1(65536):
            err.extend(chunk)
            if len(err) > MAX_STDERR_BYTES:
                # The end is kept: the last lines say what went wrong and what was skipped.
                del err[: len(err) - MAX_STDERR_BYTES]
                dropped.set()

    threads = [
        threading.Thread(target=work, daemon=True) for work in (feed, take_answer, take_messages)
    ]
    for thread in threads:
        thread.start()
    timeout = options.get("timeout")
    deadline = None if timeout is None else time.monotonic() + timeout
    timed_out = False
    try:
        while proc.poll() is None and not too_much.is_set():
            if deadline is not None and time.monotonic() > deadline:
                timed_out = True
                break
            time.sleep(0.05)
    finally:
        # Also on Ctrl+C: the transport has a group of its own and would not hear it.
        if proc.poll() is None:
            kill_process_tree(proc, grace=2.0)
        patience = time.monotonic() + 5
        for thread in threads:
            thread.join(timeout=max(0.0, patience - time.monotonic()))
        # The transport has gone and something it started may still hold its pipes. Nothing
        # is signalled now: once the leader is gone its number can belong to anyone.
        held = any(thread.is_alive() for thread in threads)
        if not held:
            # A reader still blocked holds its stream's lock, and closing would wait for it
            # for ever. Such a thread ends with this process.
            for stream in (proc.stdout, proc.stderr):
                stream.close()
    if timed_out:
        raise subprocess.TimeoutExpired(command, timeout)
    if too_much.is_set():
        raise PullError(
            f"the remote sent more than one pull may bring ({MAX_RESPONSE_BYTES} bytes); "
            "nothing was copied"
        )
    if held:
        # The answer may still be growing under a reader; it is not read half-made.
        raise PullError(
            "the transport ended but a program it started still holds its output, so "
            "nothing was copied; that program may still be running"
        )
    messages = (b"[tt] earlier messages were dropped\n" if dropped.is_set() else b"") + bytes(err)
    return subprocess.CompletedProcess(command, proc.returncode, bytes(out), messages)


def pull_once(
    remote: Remote,
    home: Path | None = None,
    runs: list[str] | None = None,
    checkpoints: bool = False,
    timeout: float = PULL_TIMEOUT_S,
    left_behind: dict[str, int] | None = None,
    run_command: Callable[..., subprocess.CompletedProcess] | None = None,
) -> dict[str, dict[str, Any]]:
    """Copy what is new on the remote. Returns `{run_id: {"files", "bytes"}}` for changed runs.

    A run with files the remote left out as too large also has `"skipped"`, a list of
    `[path, size]`, whether or not anything else of it changed. The run at which the
    remote stopped, because one pull brings no more, has `"more": True`: it and the runs
    after it are not whole until another pull.

    `left_behind`, if given, is replaced after a good pull (a failed one leaves it alone) by
    `{"files", "bytes"}` for checkpoint files the remote holds that this pull did not copy, and
    `too_big` for those no pull can copy. It stays empty when there are none, or when the
    remote's agent does not report them.
    """
    found: dict[str, int] = {}
    home = ensure_store(home)
    state_path = _state_path(home, remote)
    state = _load_state(state_path, remote)
    root = runs_dir(home)
    # A pulled run deleted here stays deleted: it is not pulled again.
    removed = set(state.get("removed") or [])
    for run in [run for run in state["runs"] if not (root / run).is_dir()]:
        state["runs"].pop(run)
        removed.add(run)
    state["removed"] = sorted(removed)
    # Runs here that this remote did not put here are never written to.
    excluded = removed | (
        {path.name for path in root.iterdir() if path.is_dir() and path.name not in state["runs"]}
        if root.is_dir()
        else set()
    )
    agent = AGENT_SOURCE.encode("utf-8")
    request = {
        "store": remote.store,
        "known": state["runs"],
        "runs": runs or [],
        "exclude": sorted(excluded),
        "checkpoints": checkpoints,
        "report_skipped": True,
        "max_file_bytes": MAX_FILE_BYTES,
        "max_bytes": MAX_PULL_BYTES,
        "agent_bytes": len(agent),
    }
    stdin = (json.dumps(request) + "\n").encode("utf-8") + agent
    try:
        result = (run_command or _run)(
            remote.command(), input=stdin, capture_output=True, timeout=timeout
        )
    except FileNotFoundError as exc:
        raise PullError(f"cannot start {exc.filename!r}; is it installed?") from None
    except subprocess.TimeoutExpired:
        raise PullError(f"no answer from {remote.label()} within {timeout:g} s") from None
    if result.returncode != 0:
        tail = (result.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-3:]
        raise PullError(f"{remote.label()}: exit code {result.returncode}: " + " | ".join(tail))
    try:
        # What came is all here already, so only the writing is under the lock a cleanup
        # holds: a manifest or a lineage is not changed while a cleanup decides from it.
        with (
            store_lock_if_free(home),
            tarfile.open(fileobj=io.BytesIO(result.stdout), mode="r|") as archive,
        ):
            changed = _apply(
                archive,
                home,
                remote,
                state,
                excluded,
                wanted=set(runs or []),
                checkpoints=checkpoints,
                left_behind=found,
            )
        if left_behind is not None:  # only after a good pull: a failed one keeps the last
            left_behind.clear()
            left_behind.update(found)
        for run, files in _skipped(result.stderr or b"", excluded).items():
            changed.setdefault(run, {"files": 0, "bytes": 0})["skipped"] = files
        if (run := _more(result.stderr or b"", excluded)) is not None:
            changed.setdefault(run, {"files": 0, "bytes": 0})["more"] = True
        return changed
    except tarfile.TarError as exc:
        raise PullError(f"{remote.label()} sent an unreadable archive: {exc}") from None
    finally:
        state["pulled_at"] = time.time()
        atomic_write_json(state_path, state)


def follow(
    remote: Remote,
    report: Callable[[dict[str, dict[str, int]] | None, str | None], None],
    interval: float = 10.0,
    max_failures: int = 5,
    stop: Callable[[], bool] = lambda: False,
    **kwargs: Any,
) -> int:
    """Pull every `interval` seconds until `stop()` or `max_failures` failures in a row."""
    failures = 0
    while not stop():
        try:
            report(pull_once(remote, **kwargs), None)
            failures = 0
        except PullError as exc:
            failures += 1
            report(None, str(exc))
            if failures >= max_failures:
                return 1
        deadline = time.monotonic() + interval
        while time.monotonic() < deadline and not stop():
            time.sleep(min(0.5, interval))
    return 0
