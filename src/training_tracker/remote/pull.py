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
import subprocess
import tarfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .._util import atomic_write_json, read_json
from ..paths import ensure_store, runs_dir
from ..store.bundle import _unsafe_part
from ..store.layout import valid_run_id
from ..store.shareable import LOCAL_STATUS_KEYS
from .agent import LEFT_MEMBER, NEVER_SENT
from .transport import Remote

AGENT_SOURCE = (Path(__file__).with_name("agent.py")).read_text(encoding="utf-8")

# Limits on one pull. The remote side is another machine's files.
MAX_PULL_BYTES = 512 * 1024**2
MAX_FILE_BYTES = 256 * 1024**2
MAX_MEMBERS = 50_000
PULL_TIMEOUT_S = 300.0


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
    for parent in [run_dir, *list(target.parents)[: len(parts) - 1]]:
        if parent.is_symlink():
            raise PullError(f"refused: {parent} is a link")
    if target.is_symlink():
        raise PullError(f"refused: {target} is a link")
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
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return {}
    out = {"files": files, "bytes": size} if files > 0 and size >= 0 else {}
    if big > 0:
        out["too_big"] = big
    return out


def _apply(
    archive: tarfile.TarFile,
    home: Path,
    remote: Remote,
    state: dict,
    excluded: set[str],
    left_behind: dict[str, int],
) -> dict[str, dict[str, int]]:
    root = runs_dir(home)
    changed: dict[str, dict[str, int]] = {}
    count = 0
    for member in archive:
        count += 1
        if count > MAX_MEMBERS:
            raise PullError(f"refused: more than {MAX_MEMBERS} files in one pull")
        if not member.isreg():
            raise PullError(f"refused: {member.name!r} is not a regular file")
        if member.name == LEFT_MEMBER:
            left_behind.update(_left_count(archive.extractfile(member)))
            continue
        if "\\" in member.name or "\x00" in member.name:
            raise PullError(f"refused: unsafe name {member.name!r}")
        run, *parts = member.name.split("/")
        if not valid_run_id(run) or run in excluded:
            raise PullError(f"refused: {member.name!r} is not a run this pull may write")
        if not parts or any(_unsafe_part(part) for part in parts) or parts[0] in NEVER_SENT:
            raise PullError(f"refused: unsafe path {member.name!r}")
        offset, size, mtime = (_header(member, f"tt.{k}") for k in ("offset", "size", "mtime_ns"))
        if offset > size or member.size != size - offset or member.size > MAX_FILE_BYTES:
            raise PullError(f"refused: {member.name!r} does not add up")
        source = archive.extractfile(member)
        data = source.read() if source is not None else b""
        if len(data) != member.size:
            raise PullError(f"refused: {member.name!r} is truncated")

        rel = "/".join(parts)
        run_dir = root / run
        run_dir.mkdir(parents=True, exist_ok=True)
        target = _target(run_dir, parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        known = state["runs"].setdefault(run, {})
        if offset:
            have = target.stat().st_size if target.is_file() else -1
            if have != offset or (known.get(rel) or [None])[0] != offset:
                known.pop(rel, None)  # out of step: the whole file comes next time
                continue
            with open(target, "ab") as handle:
                handle.write(data)
        else:
            if rel == "launch.json":
                data = _mark_launch(data, remote)
            elif rel == "status.json":
                data = _strip_status(data)
            temporary = target.with_name(target.name + ".tt-pull")
            temporary.write_bytes(data)
            os.replace(temporary, target)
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


def pull_once(
    remote: Remote,
    home: Path | None = None,
    runs: list[str] | None = None,
    checkpoints: bool = False,
    timeout: float = PULL_TIMEOUT_S,
    left_behind: dict[str, int] | None = None,
    run_command: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict[str, dict[str, int]]:
    """Copy what is new on the remote. Returns `{run_id: {"files", "bytes"}}` for changed runs.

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
        result = run_command(remote.command(), input=stdin, capture_output=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise PullError(f"cannot start {exc.filename!r}; is it installed?") from None
    except subprocess.TimeoutExpired:
        raise PullError(f"no answer from {remote.label()} within {timeout:g} s") from None
    if result.returncode != 0:
        tail = (result.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-3:]
        raise PullError(f"{remote.label()}: exit code {result.returncode}: " + " | ".join(tail))
    try:
        with tarfile.open(fileobj=io.BytesIO(result.stdout), mode="r|") as archive:
            changed = _apply(archive, home, remote, state, excluded, found)
            if left_behind is not None:  # only after a good pull: a failed one keeps the last
                left_behind.clear()
                left_behind.update(found)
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
