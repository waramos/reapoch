"""Reading run directories. Used by the CLI, the indexer, and reports."""

from __future__ import annotations

import math
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

from .._util import decode_number, pid_alive, read_json, read_jsonl, safe_join
from ..paths import runs_dir
from .layout import RunPaths

# With no certain local process check, this idle timeout determines whether
# a run still recorded as running is stale.
STALE_AFTER_S = 60.0
# A run that says "created" has a supervisor that is about to start it. With no
# live process and no activity for this long, it is not going to start.
CREATED_AFTER_S = 120.0
# Where a process's start time and the run's recorded start can differ without
# the process being another one: the clock's steps and the file's rounding.
START_TOLERANCE_S = 5.0


def _number(value: Any) -> float | None:
    """A finite number, else None; a record can hold null or text where one belongs."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:  # a whole number too large to be a float
        return None


def listed_checkpoints(records: list[Any], directory: Path) -> list[dict]:
    """The checkpoints a manifest's records leave standing, oldest first.

    An entry whose `file` would lead outside the checkpoint directory is
    left out: a manifest can come from someone else's bundle. So is one
    whose step or time is not a number, which has no place in the order.
    """
    entries: dict[str, dict] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        if "deleted" in record:
            if isinstance(record["deleted"], str):
                entries.pop(record["deleted"], None)
        elif isinstance(record.get("file"), str):
            entries[record["file"]] = record
    safe = [
        r
        for r in entries.values()
        if safe_join(directory, r["file"]) is not None
        and _number(r.get("step", 0)) is not None
        and _number(r.get("t", 0.0)) is not None
    ]
    return sorted(safe, key=lambda r: (r.get("step", 0), r.get("t", 0.0)))


def process_started(pid: int) -> float | None:
    """When the process with this id started, in Unix seconds, or None if it cannot be told.

    Linux is read from `/proc` and Windows from the process's own times; elsewhere
    the answer is None and the caller keeps to whether the process exists.
    """
    if sys.platform == "win32":
        return _windows_process_started(pid)
    if not sys.platform.startswith("linux"):
        return None
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8", errors="replace")
        # The name in the second field may hold spaces and brackets; the rest is fixed.
        ticks = int(stat.rsplit(")", 1)[1].split()[19])
        uptime = float(Path("/proc/uptime").read_text(encoding="utf-8").split()[0])
        return time.time() - (uptime - ticks / os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, IndexError, KeyError):
        return None


def _windows_process_started(pid: int) -> float | None:
    """The creation time Windows keeps for a process, as Unix seconds."""
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [
            ctypes.POINTER(wintypes.FILETIME)
        ] * 4
        kernel32.GetProcessTimes.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(0x1000, False, int(pid))  # query limited information
        if not handle:
            return None
        try:
            created, ended, kernel, user = (wintypes.FILETIME() for _ in range(4))
            if not kernel32.GetProcessTimes(
                handle,
                ctypes.byref(created),
                ctypes.byref(ended),
                ctypes.byref(kernel),
                ctypes.byref(user),
            ):
                return None
        finally:
            kernel32.CloseHandle(handle)
        ticks = (created.dwHighDateTime << 32) | created.dwLowDateTime
        # A FILETIME counts 100-nanosecond steps from 1601; Unix time starts 11,644,473,600 s later.
        return ticks / 10_000_000 - 11_644_473_600
    except (OSError, ValueError, AttributeError):
        return None


def run_being_written(status: dict) -> bool:
    """Whether a process recorded for the run is alive on this machine and may write again."""
    if status.get("host") and status["host"] != socket.gethostname():
        return False
    ended = status.get("state", "created") not in ("running", "created")
    # The supervisor writes the status once more when the script exits, whatever state the
    # script itself has recorded: a script may call `finish()` and go on with its cleanup.
    # So the run is held until the supervisor has written all of it: the status, the
    # record of a script that never called the SDK, the logs and the telemetry, some from
    # threads of their own. Its last write takes its id out of the status, so a queue
    # worker that goes on to its next job does not hold the one it has finished. A
    # supervisor from before that was recorded holds the run for as long as it lives.
    if run_process_alive(status.get("supervisor_pid"), status):
        return True
    # The script's own process counts only until it has ended the run: a notebook that has
    # finished a run stays alive and writes nothing more. `created` counts: the supervisor
    # writes that state before the script reaches `tt.init()`.
    return not ended and run_process_alive(status.get("pid"), status)


def run_process_alive(pid: Any, status: dict) -> bool:
    """Whether this process exists and is the one the run recorded, not a later one with its id.

    Each session records `session_started_at` just after its process began, so a
    process that began later than that reuses the id. A run written before that
    field existed has only the first session's `started_at`, which says nothing
    about a later session: such a run, once resumed, cannot be told this way.
    """
    if not isinstance(pid, int) or isinstance(pid, bool) or not pid_alive(pid):
        return False
    session = _number(status.get("session_started_at"))
    if pid == status.get("supervisor_pid") and pid != status.get("pid"):
        # The script moves the session's start on when it reaches the SDK. The supervisor
        # began before that, and a program given its id in between must not pass for it.
        session = _number(status.get("supervisor_started_at")) or session
    started = _number(status.get("started_at")) if session is None else session
    if started is None or (session is None and status.get("resumes")):
        return True
    began = process_started(pid)
    return began is None or began <= started + START_TOLERANCE_S


def without_aborted_resumes(events: list[dict]) -> list[dict]:
    """The events without those of a resume that never finished starting.

    Such a session writes `resume`, then `resume_aborted`, and without the launcher a
    `run_end` of its own. None of the three began or ended a stretch of training.
    """
    kept: list[dict] = []
    closing = False
    for event in events:
        kind = event.get("type") if isinstance(event, dict) else None
        if kind == "resume_aborted":
            for index in range(len(kept) - 1, -1, -1):
                if isinstance(kept[index], dict) and kept[index].get("type") == "resume":
                    del kept[index]
                    break
            closing = True
            continue
        if kind == "run_end" and closing:
            closing = False
            continue
        if kind in ("run_start", "resume"):
            closing = False
        kept.append(event)
    return kept


def drop_superseded(points: list[dict], events: list[dict]) -> list[dict]:
    """Remove points that a later resume has replaced.

    A checkpoint saved with `step=N` means N steps are complete and the next
    step index is N. When a run resumes from it, anything logged earlier at a
    step after N describes work that was thrown away, and so does anything
    logged at step N once the checkpoint had been saved.

    A point at step N that was logged before the checkpoint was saved is kept:
    it is what was measured after those N steps, such as the evaluation the
    Trainer logs just before it saves, and it is not computed again. Resume
    events written before the checkpoint's time was recorded have no
    `checkpoint_t`; for them every earlier point at step N or later is dropped,
    as it always was.
    """
    resumes: list[dict] = []
    latest: dict | None = None
    for e in events:
        if not isinstance(e, dict):
            continue
        if e.get("type") == "resume":
            latest = e
            if _number(e.get("from_step")) is not None:
                resumes.append(e)
        elif e.get("type") == "resume_aborted":
            # The session that announced the resume never started: it replaced nothing.
            if resumes and resumes[-1] is latest:
                resumes.pop()
            latest = None
    if not resumes:
        return points
    kept = points
    for resume in resumes:
        cut_time, cut_step = _number(resume.get("t")) or 0.0, resume["from_step"]
        checkpoint_t = _number(resume.get("checkpoint_t"))
        kept = [
            p
            for p in kept
            if not (
                (_number(p.get("t")) or 0.0) < cut_time
                and (_number(p.get("step")) or 0) >= cut_step
                and not (
                    checkpoint_t is not None
                    and (_number(p.get("step")) or 0) == cut_step
                    and (_number(p.get("t")) or 0.0) <= checkpoint_t
                )
            )
        ]
    return kept


def _object(path: Path) -> dict[str, Any]:
    """A JSON file's contents if it holds an object, else an empty one.

    A run can be imported from someone else's bundle, so a record may hold a
    list or a number where an object belongs. Every caller reads fields from
    the result, and one such file must not stop a command that walks the store.
    """
    data = read_json(path, {})
    return data if isinstance(data, dict) else {}


def _records(path: Path, *, any_depth: bool = False) -> list[dict]:
    """The JSON lines of a file that are objects; any other line is skipped."""
    return [r for r in read_jsonl(path, any_depth=any_depth) if isinstance(r, dict)]


def _texts(value: Any) -> list[str]:
    """The strings of a list a record holds, or none if it holds something else."""
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


class RunReader:
    """Read-only view of one run directory."""

    def __init__(self, root: Path) -> None:
        self.paths = RunPaths(Path(root))

    @property
    def id(self) -> str:
        return self.paths.run_id

    # --- small JSON documents ------------------------------------------------

    def launch(self) -> dict[str, Any]:
        return _object(self.paths.launch_json)

    def is_imported(self) -> bool:
        """True if this run came from a bundle instead of being recorded on this machine.

        `tt import` sets the mark. What an imported run recorded was written by
        someone else, so it must never choose a program, an environment or a
        directory to run in.
        """
        launch = self.launch()
        return isinstance(launch, dict) and bool(launch.get("imported"))

    def untrusted_source(self) -> str | None:
        """Where an imported or pulled run came from, or None for a local run."""
        if not self.is_imported():
            return None
        launch = self.launch()
        pulled = launch.get("pulled_from")
        if isinstance(pulled, str) and pulled:
            return f"remote:{pulled}"
        bundle = launch.get("imported_from")
        if isinstance(bundle, str) and bundle:
            return f"bundle:{bundle}"
        for event in reversed(self.events()):
            if event.get("type") == "imported":
                name = event.get("bundle")
                if isinstance(name, str) and name:
                    return f"bundle:{name}"
                return "bundle"
        return "imported"

    def meta(self) -> dict[str, Any]:
        """`run.json`, falling back to what the launcher recorded.

        The fallback covers scripts that never called `tt.init()`.
        """
        meta = self._run_record()
        if meta:
            return meta
        launch = self.launch()
        return {
            "id": self.id,
            "name": launch.get("name") or self.id,
            "project": launch.get("project") or "unsorted",
            "group": launch.get("group"),
            "tags": launch.get("tags", []),
            "created": launch.get("created"),
            "question": launch.get("question"),
            "prediction": launch.get("prediction"),
            "instrumented": False,
        }

    def _run_record(self) -> dict[str, Any]:
        return _object(self.paths.run_json)

    def config(self) -> dict[str, Any]:
        return _object(self.paths.config_json)

    def provenance(self) -> dict[str, Any]:
        return _object(self.paths.provenance_json)

    def status(self) -> dict[str, Any]:
        return _object(self.paths.status_json)

    def grid(self) -> dict[str, Any] | None:
        """The region and the sources of its electricity figures, as recorded when the run
        started; None for a run that recorded none (see `store/regions.py`)."""
        return _object(self.paths.grid_json) or None

    def last_activity(self) -> float:
        """Most recent modification time of any file a live run keeps writing."""
        latest = 0.0
        for path in (
            self.paths.system,
            self.paths.scalars,
            self.paths.status_json,
            self.paths.stdout,
        ):
            try:
                latest = max(latest, path.stat().st_mtime)
            except OSError:
                continue
        return latest

    def state(self) -> str:
        """The stored state, or `stale` if a running run has clearly died.

        A state that is not text, which only a crafted file holds, is `unknown`.
        """
        status = self.status()
        state = status.get("state", "created")
        if not isinstance(state, str):
            # The index stores the state as text, and every listing shows it as a word.
            return "unknown"
        if state not in ("running", "created"):
            return state
        host = status.get("host")
        pids = [status.get("pid"), status.get("supervisor_pid")]
        if state == "running" and (not host or host == socket.gethostname()) and any(pids):
            if not any(run_process_alive(pid, status) for pid in pids if pid):
                return "stale"
        latest = self.last_activity()
        if state == "created":
            # A run still being set up may have no status yet; its launch record counts.
            for path in (self.paths.launch_json, self.paths.run_json):
                try:
                    latest = max(latest, path.stat().st_mtime)
                except OSError:
                    continue
        # A clock that stepped back leaves a modification time in the future. That
        # says nothing about activity, so it must not stand in for it.
        age = time.time() - latest
        if 0 <= age < (STALE_AFTER_S if state == "running" else CREATED_AFTER_S):
            return state
        host = status.get("host")
        if host and host != socket.gethostname():
            return "stale"  # cannot check a PID on another machine
        pids = [status.get("pid"), status.get("supervisor_pid")]
        if any(run_process_alive(pid, status) for pid in pids if pid):
            return state
        return "stale"

    # --- time series ---------------------------------------------------------

    def events(self) -> list[dict]:
        return _records(self.paths.events)

    def scalars(self) -> list[dict]:
        """Scalar records in file order, with superseded points removed."""
        # Their readers keep a point's step, time and numbers, so no depth limit is needed.
        return drop_superseded(_records(self.paths.scalars, any_depth=True), self.events())

    def series(self, keys: list[str] | None = None) -> dict[str, list[tuple[int, float, float]]]:
        """`{key: [(step, t, value), ...]}` with non-finite values decoded."""
        wanted = set(keys) if keys else None
        out: dict[str, list[tuple[int, float, float]]] = {}
        for record in self.scalars():
            step, t = record.get("step", 0), _number(record.get("t")) or 0.0
            if isinstance(step, bool) or not isinstance(step, int):
                continue  # a point with no step cannot be placed on a curve
            metrics = record.get("m")
            for key, raw in (metrics if isinstance(metrics, dict) else {}).items():
                if wanted is not None and key not in wanted:
                    continue
                value = decode_number(raw)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                try:
                    value = float(value)
                except OverflowError:  # a whole number too large to be a float
                    continue
                out.setdefault(key, []).append((step, t, value))
        return out

    def summary(self) -> dict[str, dict[str, float]]:
        """Endpoints, finite extrema and mean, and counts per metric."""
        out: dict[str, dict[str, float]] = {}
        for key, points in self.series().items():
            finite = [p for p in points if math.isfinite(p[2])]
            count, finite_count = len(points), len(finite)
            entry: dict[str, float] = {
                "first": points[0][2],
                "first_step": points[0][0],
                "nonfinite": count - finite_count,
                "last": points[-1][2],
                "last_step": points[-1][0],
                "count": count,
            }
            if finite:
                low = min(finite, key=lambda p: p[2])
                high = max(finite, key=lambda p: p[2])
                entry.update(min=low[2], min_step=low[0], max=high[2], max_step=high[0])
                entry["mean"] = sum(p[2] / finite_count for p in finite)
            out[key] = entry
        return out

    def declarations(self) -> dict[str, Any]:
        """What the run declared about its task and metrics; see `store/declarations.py`."""
        # Imported here because that module imports this one.
        from .declarations import load

        return load(self)

    def best(self, name: str) -> dict[str, Any] | None:
        """The best finite value and step of a metric with a declared direction, else None."""
        from .declarations import best

        return best(self, name)

    def system(self) -> list[dict]:
        return _records(self.paths.system)

    def timing(self) -> list[dict]:
        return _records(self.paths.timing)

    # --- manifests and annotations -------------------------------------------

    def checkpoints(self) -> list[dict]:
        """Checkpoints that still exist, oldest first.

        An entry whose `file` would lead outside the checkpoint directory is
        left out: a manifest can come from someone else's bundle.
        """
        return listed_checkpoints(
            read_jsonl(self.paths.checkpoint_manifest), self.paths.checkpoints_dir
        )

    def artifacts(self) -> list[dict]:
        """Recorded artifacts, leaving out any whose `file` leads outside `artifacts/`."""
        directory = self.paths.artifacts_dir
        return [
            r
            for r in read_jsonl(self.paths.artifact_manifest)
            if isinstance(r, dict) and safe_join(directory, r.get("file")) is not None
        ]

    def annotations(self) -> dict[str, Any]:
        """Tags, note and archive flag after applying every later edit in order."""
        meta = self.meta()
        # The same rule as for the edits below: tags that are not a list are not read.
        tags = list(meta["tags"]) if isinstance(meta.get("tags"), list) else []
        note, archived = "", False
        # Only what `tt tag` and the server write is read: a bundle's or a hand-edited file
        # can hold anything, and "false" must not archive a run or a number become a tag.
        for record in _records(self.paths.annotations):
            if isinstance(record.get("tags"), list):
                tags = _texts(record["tags"])
            for tag in _texts(record.get("add_tags")):
                if tag not in tags:
                    tags.append(tag)
            for tag in _texts(record.get("remove_tags")):
                if tag in tags:
                    tags.remove(tag)
            if isinstance(record.get("note"), str):
                note = record["note"]
            if isinstance(record.get("archived"), bool):
                archived = record["archived"]
        return {"tags": tags, "note": note, "archived": archived}

    def log_tail(self, stream: str = "stdout", max_bytes: int = 16384) -> str:
        path = self.paths.stderr if stream == "stderr" else self.paths.stdout
        try:
            with open(path, "rb") as handle:
                handle.seek(0, 2)
                size = handle.tell()
                handle.seek(max(0, size - max_bytes))
                return handle.read().decode("utf-8", errors="replace")
        except OSError:
            return ""


def is_run_dir(path: Path) -> bool:
    return path.is_dir() and ((path / "run.json").is_file() or (path / "launch.json").is_file())


def list_runs(home: Path | None = None, project: str | None = None) -> list[RunReader]:
    """Every run in the store, ordered by recorded creation time, then id."""
    root = runs_dir(home)
    if not root.is_dir():
        return []
    runs = [RunReader(p) for p in sorted(root.iterdir()) if is_run_dir(p)]
    if project is not None:
        runs = [r for r in runs if r.meta().get("project") == project]

    def order(reader: RunReader) -> tuple[float, str]:
        created = reader.meta().get("created")
        if isinstance(created, bool) or not isinstance(created, (int, float)):
            return 0.0, reader.id
        try:
            value = float(created)  # an integer too large for a float raises
        except OverflowError:
            return 0.0, reader.id
        return (value if math.isfinite(value) else 0.0), reader.id

    return sorted(runs, key=order)


class RunNotFound(LookupError):
    """No run, or no copy of one, matches the reference."""

    def __init__(self, message: str, *, hint: str | None = "tt ls") -> None:
        super().__init__(message)
        self.hint = hint


class RunAmbiguous(LookupError):
    """More than one run matches the reference."""

    def __init__(self, message: str, *, candidates: list[str] | None = None) -> None:
        super().__init__(message)
        self.candidates = list(candidates) if candidates else []


class MetricNotFound(LookupError):
    """No metric of the run matches the name or pattern."""

    def __init__(self, message: str, *, candidates: list[str] | None = None) -> None:
        super().__init__(message)
        self.candidates = list(candidates) if candidates else []


def find_run(ref: str, home: Path | None = None) -> RunReader:
    """Resolve a run by `latest`, exact id, unique id prefix or suffix, or unique name.

    A part of an id counts from four characters on. An id ends in four random
    characters, so a shorter reference, such as a run named `a` or `r1`, would
    sooner or later be the end of some other run's id and find that run.
    """
    runs = list_runs(home)
    if not runs:
        raise RunNotFound("the store has no runs")
    if ref in ("latest", "last", "-1"):
        return runs[-1]
    exact = [r for r in runs if r.id == ref]
    if exact:
        return exact[0]
    matches = [r for r in runs if len(ref) >= 4 and (r.id.startswith(ref) or r.id.endswith(ref))]
    if not matches:
        matches = [r for r in runs if r.meta().get("name") == ref]
    if not matches:
        raise RunNotFound(f"no run matches {ref!r}")
    if len(matches) > 1:
        ids = ", ".join(r.id for r in matches[:5])
        raise RunAmbiguous(f"{ref!r} is ambiguous: {ids}", candidates=[r.id for r in matches])
    return matches[0]
