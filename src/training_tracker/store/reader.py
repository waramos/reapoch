"""Reading run directories. Used by the CLI, the indexer, and reports."""

from __future__ import annotations

import math
import socket
import time
from pathlib import Path
from typing import Any

from .._util import decode_number, pid_alive, read_json, read_jsonl, safe_join
from ..paths import runs_dir
from .layout import RunPaths

# A run that says "running" but has written nothing for this long, and whose
# process is gone, is reported as stale.
STALE_AFTER_S = 60.0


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
    resumes = [e for e in events if e.get("type") == "resume" and "from_step" in e]
    if not resumes:
        return points
    kept = points
    for resume in resumes:
        cut_time, cut_step = resume.get("t", 0.0), resume["from_step"]
        kept = [
            p
            for p in kept
            if not (
                p.get("t", 0.0) < cut_time
                and p.get("step", 0) >= cut_step
                and not (
                    "checkpoint_t" in resume
                    and p.get("step", 0) == cut_step
                    and p.get("t", 0.0) <= resume["checkpoint_t"]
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

    def meta(self) -> dict[str, Any]:
        """`run.json`, falling back to what the launcher recorded.

        The fallback covers scripts that never called `tt.init()`.
        """
        meta = _object(self.paths.run_json)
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

    def config(self) -> dict[str, Any]:
        return _object(self.paths.config_json)

    def provenance(self) -> dict[str, Any]:
        return _object(self.paths.provenance_json)

    def status(self) -> dict[str, Any]:
        return _object(self.paths.status_json)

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
        """The stored state, or `stale` if a running run has clearly died."""
        status = self.status()
        state = status.get("state", "created")
        if state != "running":
            return state
        if time.time() - self.last_activity() < STALE_AFTER_S:
            return state
        host = status.get("host")
        if host and host != socket.gethostname():
            return "stale"  # cannot check a PID on another machine
        pids = [status.get("pid"), status.get("supervisor_pid")]
        if any(pid_alive(pid) for pid in pids if pid):
            return state
        return "stale"

    # --- time series ---------------------------------------------------------

    def events(self) -> list[dict]:
        return read_jsonl(self.paths.events)

    def scalars(self) -> list[dict]:
        """Scalar records in file order, with superseded points removed."""
        return drop_superseded(read_jsonl(self.paths.scalars), self.events())

    def series(self, keys: list[str] | None = None) -> dict[str, list[tuple[int, float, float]]]:
        """`{key: [(step, t, value), ...]}` with non-finite values decoded."""
        wanted = set(keys) if keys else None
        out: dict[str, list[tuple[int, float, float]]] = {}
        for record in self.scalars():
            step, t = record.get("step", 0), record.get("t", 0.0)
            for key, raw in (record.get("m") or {}).items():
                if wanted is not None and key not in wanted:
                    continue
                value = decode_number(raw)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    out.setdefault(key, []).append((step, t, float(value)))
        return out

    def summary(self) -> dict[str, dict[str, float]]:
        """Last, min, max, mean and count per metric, over finite values."""
        out: dict[str, dict[str, float]] = {}
        for key, points in self.series().items():
            finite = [v for _, _, v in points if math.isfinite(v)]
            entry: dict[str, float] = {
                "last": points[-1][2],
                "last_step": points[-1][0],
                "count": len(points),
            }
            if finite:
                entry["min"] = min(finite)
                entry["max"] = max(finite)
                entry["mean"] = sum(finite) / len(finite)
            out[key] = entry
        return out

    def system(self) -> list[dict]:
        return read_jsonl(self.paths.system)

    def timing(self) -> list[dict]:
        return read_jsonl(self.paths.timing)

    # --- manifests and annotations -------------------------------------------

    def checkpoints(self) -> list[dict]:
        """Checkpoints that still exist, oldest first.

        An entry whose `file` would lead outside the checkpoint directory is
        left out: a manifest can come from someone else's bundle.
        """
        entries: dict[str, dict] = {}
        for record in read_jsonl(self.paths.checkpoint_manifest):
            if not isinstance(record, dict):
                continue
            if "deleted" in record:
                if isinstance(record["deleted"], str):
                    entries.pop(record["deleted"], None)
            elif isinstance(record.get("file"), str):
                entries[record["file"]] = record
        directory = self.paths.checkpoints_dir
        safe = [r for r in entries.values() if safe_join(directory, r["file"]) is not None]
        return sorted(safe, key=lambda r: (r.get("step", 0), r.get("t", 0.0)))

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
        tags = list(meta.get("tags") or [])
        note, archived = "", False
        for record in read_jsonl(self.paths.annotations):
            if "tags" in record:
                tags = list(record["tags"])
            for tag in record.get("add_tags", []):
                if tag not in tags:
                    tags.append(tag)
            for tag in record.get("remove_tags", []):
                if tag in tags:
                    tags.remove(tag)
            if "note" in record:
                note = record["note"]
            if "archived" in record:
                archived = bool(record["archived"])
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


def find_run(ref: str, home: Path | None = None) -> RunReader:
    """Resolve a run by `latest`, exact id, unique id prefix or suffix, or unique name.

    A part of an id counts from four characters on. An id ends in four random
    characters, so a shorter reference, such as a run named `a` or `r1`, would
    sooner or later be the end of some other run's id and find that run.
    """
    runs = list_runs(home)
    if not runs:
        raise LookupError("the store has no runs")
    if ref in ("latest", "last", "-1"):
        return runs[-1]
    exact = [r for r in runs if r.id == ref]
    if exact:
        return exact[0]
    matches = [r for r in runs if len(ref) >= 4 and (r.id.startswith(ref) or r.id.endswith(ref))]
    if not matches:
        matches = [r for r in runs if r.meta().get("name") == ref]
    if not matches:
        raise LookupError(f"no run matches {ref!r}")
    if len(matches) > 1:
        ids = ", ".join(r.id for r in matches[:5])
        raise LookupError(f"{ref!r} is ambiguous: {ids}")
    return matches[0]
