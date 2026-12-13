"""Freeing disk space in the store: what `tt gc` does. Standard library only.

Checkpoints are what fills a disk. A finished run rarely needs all of them, so
a cleanup keeps, for each run that ended a while ago:

- the newest few checkpoints,
- the best one by the run's own metric,
- the ones the run itself was set to keep for good: every Nth save and each
  that improved (`[checkpoints] keep_every` and `keep_improved`), and
- every checkpoint another run declared as its starting point, so that no
  lineage is left pointing at a file that is gone.

It also removes temporary files a crash left behind, and empties the trash of
runs that were removed long enough ago. Until then `tt restore` brings a
removed run back (`store/trash.py`).

Deleting is the one thing in this project that cannot be undone, so the work is
split in two. `plan` only reads and returns what would be removed. `apply`
carries a plan out, and checks every file again as it goes: a run that started
again in the meantime is left alone, and nothing is deleted through a symbolic
link or junction or outside the store.
"""

from __future__ import annotations

import json
import math
import os
import stat
import time
import unicodedata
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .._util import now, read_jsonl, safe_join
from ..paths import runs_dir, trash_dir, tt_home
from . import retention
from .reader import RunReader, list_runs, listed_checkpoints, run_being_written
from .trash import StoreBusy, record_purged, store_lock
from .writer import JsonlWriter

# A run in one of these states is over. `stale` is a run whose process died.
ENDED_STATES = ("finished", "failed", "stopped", "stale")
_DAY = 86400.0
# Temporary files are written and renamed within seconds; one this old is debris.
_TEMP_AGE_S = _DAY
_FALLBACK_METRIC = ("val/loss", "min")
_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)


@dataclass
class Policy:
    """What a cleanup keeps. The defaults are the `[gc]` settings' defaults."""

    older_than_days: float = 14.0
    keep_last: int = 1
    keep_best: bool = True
    trash_days: float = 30.0
    project: str | None = None

    def __post_init__(self) -> None:
        for name in ("older_than_days", "trash_days"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number of days")
            if not _finite(value) or value < 0:
                raise ValueError(f"{name} must be zero or more days")
        if isinstance(self.keep_last, bool) or not isinstance(self.keep_last, int):
            raise ValueError("keep_last must be a whole number")
        if self.keep_last < 0:
            raise ValueError("keep_last must be zero or more")


def _finite(value: Any) -> bool:
    """Whether this is a number a time or a count of days can be: a whole number too
    large for a float is not, and asking `math.isfinite` about one raises."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


# --- looking at files without following links -----------------------------------------


def _lstat(path: Path | str) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except OSError:
        return None


def _is_link(info: os.stat_result) -> bool:
    """True for a symbolic link, and on Windows for a junction or other redirection."""
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & _REPARSE_POINT
    )


def _plain_file(path: Path) -> os.stat_result | None:
    info = _lstat(path)
    return info if info is not None and not _is_link(info) and stat.S_ISREG(info.st_mode) else None


def _identity(path: Path, info: os.stat_result) -> Any:
    """Which file this is, whatever it is called: `STEP-1.PT` and `step-1.pt` are one file
    under two names where the file system ignores case, and so are two hard links."""
    if info.st_ino:
        return (info.st_dev, info.st_ino)
    # No file number to go by. Two names that differ only in case or in how their letters
    # are composed are taken for one file: that can only keep more than it need.
    return unicodedata.normalize("NFC", os.path.realpath(path)).casefold()


def _identities(path: Path) -> set[Any]:
    """The file a name stands for, and the file it leads to when it is a link."""
    found = set()
    info = _lstat(path)
    if info is not None:
        found.add(_identity(path, info))
        if _is_link(info):
            try:
                found.add(_identity(Path(os.path.realpath(path)), os.stat(path)))
            except OSError:
                pass
    return found


_MISSING: Any = object()


def _plain_bytes(path: Path) -> Any:
    """What a file holds, `_MISSING` when there is no such file, or None when it is there
    and what it holds cannot be told: a link, something that is not a file, or a read
    that fails, at opening or after."""
    try:
        info = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return _MISSING
    except OSError:
        return None
    if _is_link(info) or not stat.S_ISREG(info.st_mode):
        return None
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except OSError:
        return None


def _lines(path: Path, whole: bool = False) -> list[Any] | None:
    """The records of a JSON-lines file, or None when what it holds cannot be told.

    The store's ordinary readers take a file that cannot be read for an empty one, which
    is right for showing a run and wrong for deciding what to delete: a manifest that
    opens and then fails to read would leave every file it records looking unrecorded.
    Here a file that is not there has no records, and one that is a link, cannot be
    read, or holds a whole line that is not JSON is unknown. What follows the last line
    break is what a crash leaves: it counts if it reads as a record, and is passed over
    if not, unless `whole` asks for every piece to read.
    """
    data = _plain_bytes(path)
    if data is _MISSING:
        return []
    if data is None:
        return None
    records = []
    pieces = data.split(b"\n")
    for number, raw in enumerate(pieces):
        raw = raw.strip()
        if not raw:
            continue
        try:
            records.append(json.loads(raw))
        except (ValueError, RecursionError):
            if whole or number < len(pieces) - 1:
                return None
    return records


def _record(path: Path) -> dict[str, Any] | None:
    """The object a JSON file holds, an empty one for a file that is not there, or None
    when the file is there and does not read as an object."""
    data = _plain_bytes(path)
    if data is _MISSING:
        return {}
    if data is None:
        return None
    try:
        found = json.loads(data)
    except (ValueError, RecursionError):
        return None
    return found if isinstance(found, dict) else None


class _Frozen(RunReader):
    """A run as its records were read, once and strictly.

    Whether a run is over, which project it is in, what it was set to keep and which
    files it records all decide what is deleted. Each is read one time, and everything
    the cleanup works out comes from that one reading, so a read that fails the second
    time cannot change the answer half-way.
    """

    def __init__(self, root: Path, records: dict[str, dict[str, Any]], manifests: list[Any]):
        super().__init__(root)
        self._records = records
        self.manifest, self.artifact_lines = manifests

    def _run_record(self) -> dict[str, Any]:
        return self._records["run"]

    def launch(self) -> dict[str, Any]:
        return self._records["launch"]

    def status(self) -> dict[str, Any]:
        return self._records["status"]

    def provenance(self) -> dict[str, Any]:
        return self._records["provenance"]

    def checkpoints(self) -> list[dict]:
        return listed_checkpoints(self.manifest, self.paths.checkpoints_dir)


def _frozen(reader: RunReader) -> _Frozen | str:
    """The run read strictly, or why it cannot be: then nothing of it is removed."""
    paths = reader.paths
    records = {}
    for key, path in (
        ("run", paths.run_json),
        ("launch", paths.launch_json),
        ("status", paths.status_json),
        ("provenance", paths.provenance_json),
    ):
        found = _record(path)
        if found is None:
            return f"its {path.name} cannot be read"
        records[key] = found
    manifests = []
    for path in (paths.checkpoint_manifest, paths.artifact_manifest):
        lines = _lines(path)
        if lines is None:
            return "a manifest is not followed"
        manifests.append(lines)
    # A removal is recorded in the event log, which is written where it is.
    events = _lstat(paths.events)
    if events is not None and (_is_link(events) or not stat.S_ISREG(events.st_mode)):
        return "its event log is not a plain file"
    return _Frozen(paths.root, records, manifests)


def _recorded(reader: _Frozen) -> set[Any] | None:
    """The files a run's manifests name, as they are on disk, or None when that cannot be told.

    A file that is recorded is not debris, whatever its name ends in: a checkpoint saved
    with the suffix `.tmp` is a checkpoint, and so is the file a recorded link leads to.
    A manifest that names something this module will not follow (a path that leaves the
    directory, a name the system may read as another) leaves it unknown which files are
    recorded, and then nothing of the run is removed as debris.
    """
    found: set[Any] = set()
    for directory, records in (
        (reader.paths.checkpoints_dir, reader.manifest),
        (reader.paths.artifacts_dir, reader.artifact_lines),
    ):
        for record in records:
            if not isinstance(record, dict) or "file" not in record:
                continue
            path = safe_join(directory, record["file"])
            if path is None:
                return None
            found |= _identities(path)
    return found


def _plain_dir(path: Path) -> os.stat_result | None:
    info = _lstat(path)
    return info if info is not None and not _is_link(info) and stat.S_ISDIR(info.st_mode) else None


def _walk(root: Path) -> Iterator[tuple[Path, os.stat_result]]:
    """Every regular file below `root`. Links and junctions are neither entered nor returned."""
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            names = sorted(os.listdir(directory))
        except OSError:
            continue
        for name in names:
            path = directory / name
            info = _lstat(path)
            if info is None or _is_link(info):
                continue
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif stat.S_ISREG(info.st_mode):
                yield path, info


def tree_size(root: Path) -> int:
    """Bytes in the regular files below `root`, not counting anything behind a link."""
    return sum(info.st_size for _, info in _walk(root))


def _resolved(path: Path) -> Path | None:
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return None


# --- deciding what to keep --------------------------------------------------------------


def _declared_hashes(home: Path, cache: dict[str, Any] | None = None) -> tuple[set[str], list[str]]:
    """SHA-256 of every file some run declared as an input, and the runs whose
    declarations cannot be read. With any of those, which checkpoints another run
    started from is unknown.

    Every directory under `runs/` and in the trash is looked in, whether or not the
    rest of it still reads as a run: a run whose `run.json` is damaged still started from what it
    started from. A line that does not read, the last included, is unknown too.
    """
    hashes: set[str] = set()
    unread: list[str] = []
    # A run in the trash can be restored, so what it started from is kept until it is
    # purged.
    for root, prefix in ((runs_dir(home), ""), (trash_dir(home), "trash/")):
        try:
            names = sorted(os.listdir(root))
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            unread.append(prefix or ".")
            continue
        for name in names:
            path = RunReader(root / name).paths.lineage
            # Applying asks again before each run. A file that has not changed since it
            # was last read is not read again.
            info = _lstat(path)
            mark = None
            # A file written in the last moments can change again and look the same, and
            # so can one the system gives no number: those are read every time.
            if info is not None and info.st_ino and time.time_ns() - info.st_mtime_ns > 2e9:
                mark = (
                    info.st_dev,
                    info.st_ino,
                    info.st_mode,
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                )
            known = cache.get(str(path)) if cache is not None else None
            if known is not None and mark is not None and known[0] == mark:
                found = known[1]
            else:
                records = _lines(path, whole=True)
                found = None
                if records is not None:
                    found = set()
                    for record in records:
                        value = record.get("sha256") if isinstance(record, dict) else None
                        if isinstance(value, str) and value:
                            found.add(value.lower())
                if cache is not None and mark is not None:
                    cache[str(path)] = (mark, found)
            if found is None:
                unread.append(prefix + name)
            else:
                hashes |= found
    return hashes, unread


def _best_metric(
    reader: RunReader, entries: list[dict[str, Any]], manifest: list[Any] | None = None
) -> tuple[str, str] | None:
    """The metric this run's best checkpoint is judged by, and whether lower or higher is better."""
    if manifest is None:
        manifest = read_jsonl(reader.paths.checkpoint_manifest)
    # What the run itself last said, which a script may have set after it started.
    for record in reversed(manifest):
        policy = record.get("policy") if isinstance(record, dict) else None
        if isinstance(policy, dict):
            name = policy.get("best_metric")
            if isinstance(name, str) and name:
                return name, "max" if policy.get("mode") == "max" else "min"
            break
    recorded = reader.provenance().get("settings")
    recorded = recorded.get("checkpoints") if isinstance(recorded, dict) else None
    recorded = recorded if isinstance(recorded, dict) else {}
    name = recorded.get("best_metric")
    if isinstance(name, str) and name:
        return name, "max" if recorded.get("mode") == "max" else "min"
    name, mode = _FALLBACK_METRIC
    if any(name in (entry.get("metrics") or {}) for entry in entries):
        return name, mode
    return None


def _kept_by_the_run(
    reader: RunReader, entries: list[dict[str, Any]], manifest: list[Any] | None = None
) -> dict[str, str]:
    """Checkpoints the run was set to keep for good: every Nth save, and each that improved.

    Someone who asked for every tenth checkpoint wants a history of the training. A cleanup
    that took those away because the run is old would undo the setting.
    """
    if manifest is None:
        manifest = read_jsonl(reader.paths.checkpoint_manifest)
    policy: Any = None
    # What the run itself last said, which a script may have set after it started.
    for record in reversed(manifest):
        if isinstance(record, dict) and isinstance(record.get("policy"), dict):
            policy = record["policy"]
            break
    if policy is None:
        recorded = reader.provenance().get("settings")
        policy = recorded.get("checkpoints") if isinstance(recorded, dict) else None
    policy = policy if isinstance(policy, dict) else {}
    every = policy.get("keep_every")
    every = every if isinstance(every, int) and not isinstance(every, bool) and every > 0 else 0
    wants_improved = policy.get("keep_improved") is True
    if not every and not wants_improved:
        return {}
    name, mode = _best_metric(reader, entries, manifest) or (None, "min")
    nth, improved = retention.marks(retention.saves(manifest), every, name, mode)
    reasons = {}
    for entry in entries:
        if entry["file"] in nth:
            reasons[entry["file"]] = "the run keeps one of every few"
        elif wants_improved and entry["file"] in improved:
            reasons[entry["file"]] = "improved when saved"
    return reasons


def _best(entries: list[dict[str, Any]], metric: tuple[str, str] | None) -> str | None:
    if metric is None:
        return None
    name, mode = metric
    scored = []
    for entry in entries:
        value = (entry.get("metrics") or {}).get(name)
        if _finite(value):
            scored.append((float(value), entry["file"]))
    if not scored:
        return None
    return (min if mode == "min" else max)(scored, key=lambda pair: pair[0])[1]


def _ended_at(reader: RunReader) -> float:
    """When the run last wrote anything."""
    latest = reader.last_activity()
    if latest:
        return latest
    info = _lstat(reader.paths.root)
    return info.st_mtime if info is not None else 0.0


def _own_directory(reader: RunReader, runs_root: Path | None) -> str | None:
    """None if the run directory is a real directory of this store, else why it is not."""
    if _plain_dir(reader.paths.root) is None:
        return "the run directory is a link, not a directory"
    resolved = _resolved(reader.paths.root)
    if runs_root is None or resolved is None or resolved.parent != runs_root:
        return "the run directory is not inside the store"
    # safe_join looks for links below the directory it is given, not at the directory itself.
    checkpoints = _lstat(reader.paths.checkpoints_dir)
    if checkpoints is not None and _is_link(checkpoints):
        return "the checkpoints directory is a link, not a directory"
    return None


def _plan_run(
    reader: _Frozen, policy: Policy, protected: set[str] | None, cutoff: float, at: float
) -> dict[str, Any]:
    """What to remove from one run that is over. Reads only."""
    directory = reader.paths.checkpoints_dir
    present = []
    odd = []
    manifest = reader.manifest
    recorded = _recorded(reader)
    if recorded is None:
        # Which files this run records cannot be told, so none of them is chosen for
        # removal, as a checkpoint or as debris.
        why = "a manifest is not followed"
        return {"checkpoints": [], "kept": [], "temporary": [], "skipped": [{"why": why}]}
    manifests = _identities(reader.paths.checkpoint_manifest)
    linked: set[Any] = set()
    for entry in reader.checkpoints():
        path = safe_join(directory, entry["file"])
        info = _lstat(path) if path is not None else None
        if info is None:
            continue  # recorded but already gone
        if _is_link(info) or not stat.S_ISREG(info.st_mode):
            odd.append({"file": entry["file"], "why": "not a regular file"})
            linked |= _identities(path)
            continue
        if _identity(path, info) in manifests:
            odd.append({"file": entry["file"], "why": "the manifest itself"})
            continue
        # Which file this is, whatever the record calls it: on a file system that ignores
        # case, `STEP-1.PT` and `step-1.pt` are one file under two names.
        present.append({**entry, "size": info.st_size, "_identity": _identity(path, info)})

    remove: list[dict[str, Any]] = []
    kept: list[dict[str, str]] = []
    if _ended_at(reader) <= cutoff:
        keep: dict[str, str] = {}
        if policy.keep_last > 0:
            for entry in present[-policy.keep_last :]:
                keep[entry["file"]] = "newest"
        if policy.keep_best:
            best = _best(present, _best_metric(reader, present, manifest))
            if best is not None:
                keep.setdefault(best, "best")
        for name, why in _kept_by_the_run(reader, present, manifest).items():
            keep.setdefault(name, why)
        for entry in present:
            digest = entry.get("sha256")
            if protected is None:
                keep.setdefault(entry["file"], "what other runs started from cannot be told")
            elif not isinstance(digest, str) or not digest:
                # Without a hash there is no telling whether another run started from it.
                keep.setdefault(entry["file"], "no recorded hash")
            elif digest.lower() in protected:
                keep.setdefault(entry["file"], "another run started from it")
        for entry in present:
            if entry["_identity"] in linked:
                keep.setdefault(entry["file"], "a recorded link leads to it")
        held = {entry["_identity"]: entry["file"] for entry in present if entry["file"] in keep}
        for entry in present:
            if entry["file"] in keep:
                kept.append({"file": entry["file"], "why": keep[entry["file"]]})
            elif entry["_identity"] in held:
                # Another record of a file that is kept: removing it by this name would
                # remove the kept file.
                same = held[entry["_identity"]]
                kept.append({"file": entry["file"], "why": f"the same file as {same}"})
            else:
                remove.append(
                    {"file": entry["file"], "size": entry["size"], "step": entry.get("step")}
                )

    temporary = []
    for path, info in _walk(reader.paths.root):
        if _identity(path, info) in recorded:
            continue
        if path.name.endswith(".tmp") and info.st_mtime <= at - _TEMP_AGE_S:
            relative = path.relative_to(reader.paths.root).as_posix()
            temporary.append({"file": relative, "size": info.st_size})
    return {"checkpoints": remove, "kept": kept, "temporary": temporary, "skipped": odd}


def plan(
    home: Path | None = None, policy: Policy | None = None, at: float | None = None
) -> dict[str, Any]:
    """Work out what a cleanup would remove. Nothing is deleted or written.

    The result holds names relative to the store only, never a full path, so it
    can be printed or shared. `at` is the time the cleanup is judged from,
    which is now unless given.
    """
    home = Path(home) if home is not None else tt_home()
    policy = policy or Policy()
    at = now() if at is None else at
    if not _finite(at):
        raise ValueError("at must be a time")
    cutoff = at - policy.older_than_days * _DAY
    # Nothing is deleted through a link, and that holds for the directory of runs too.
    linked_runs = _lstat(runs_dir(home)) is not None and _plain_dir(runs_dir(home)) is None
    runs = [] if linked_runs else list_runs(home)
    declared, unread = _declared_hashes(home)
    protected = None if unread else declared
    runs_root = _resolved(runs_dir(home))

    result: dict[str, Any] = {
        "at": at,
        "policy": asdict(policy),
        "runs": [],
        "trash": [],
        "skipped": [],
        "active_runs": 0,
        "recent_runs": 0,
    }
    if linked_runs:
        result["skipped"].append({"why": "the runs directory is a link, not a directory"})
    for run_id in unread:
        why = "its lineage cannot be read, so no checkpoint of any run is removed"
        result["skipped"].append({"run_id": run_id, "why": why})
    for listed in runs:
        reader = _frozen(listed)
        if isinstance(reader, str):
            result["skipped"].append({"run_id": listed.id, "why": reader})
            continue
        project = reader.meta().get("project")
        project = project if isinstance(project, str) and project else "unsorted"
        if policy.project is not None and project != policy.project:
            continue
        state = reader.state()
        # A script may call `finish()` and go on; its supervisor writes once more after it.
        if state not in ENDED_STATES or run_being_written(reader.status()):
            result["active_runs"] += 1
            continue
        problem = _own_directory(reader, runs_root)
        if problem:
            result["skipped"].append({"run_id": reader.id, "why": problem})
            continue
        found = _plan_run(reader, policy, protected, cutoff, at)
        for item in found.pop("skipped"):
            result["skipped"].append({"run_id": reader.id, **item})
        if _ended_at(reader) > cutoff:
            result["recent_runs"] += 1
        result["runs"].append({"run_id": reader.id, "project": project, "state": state, **found})

    # The trash holds whole runs of any project, so a project filter leaves it alone.
    trash = trash_dir(home)
    if policy.project is None and _plain_dir(trash) is not None:
        for name in sorted(os.listdir(trash)):
            path = trash / name
            info = _plain_dir(path)
            if info is None:
                result["skipped"].append({"trash": name, "why": "not a plain directory"})
            elif info.st_mtime <= at - policy.trash_days * _DAY:
                age = (at - info.st_mtime) / _DAY
                result["trash"].append({"name": name, "size": tree_size(path), "age_days": age})
    result["totals"] = totals(result)
    return result


def totals(result: dict[str, Any]) -> dict[str, Any]:
    """Counts and bytes of a plan, overall and per project."""
    projects: dict[str, dict[str, int]] = {}
    for run in result["runs"]:
        entry = projects.setdefault(run["project"], {"runs": 0, "checkpoints": 0, "bytes": 0})
        entry["runs"] += 1
        entry["checkpoints"] += len(run["checkpoints"])
        entry["bytes"] += sum(item["size"] for item in run["checkpoints"])
    temporary = [item for run in result["runs"] for item in run["temporary"]]
    freed = (
        sum(entry["bytes"] for entry in projects.values())
        + sum(item["size"] for item in temporary)
        + sum(item["size"] for item in result["trash"])
    )
    return {
        "runs_examined": len(result["runs"]),
        "checkpoints": sum(entry["checkpoints"] for entry in projects.values()),
        "temporary_files": len(temporary),
        "trash": len(result["trash"]),
        "bytes": freed,
        "projects": projects,
    }


# --- deleting ---------------------------------------------------------------------------


def _remove_tree(root: Path) -> None:
    """Delete a directory and everything in it, removing links without following them."""
    if _plain_dir(root) is None:
        raise NotADirectoryError("not a plain directory")
    for name in os.listdir(root):
        path = root / name
        info = _lstat(path)
        if info is None:
            continue
        if _is_link(info):
            try:
                os.unlink(path)
            except OSError:
                os.rmdir(path)  # a junction, or a link to a directory on Windows
        elif stat.S_ISDIR(info.st_mode):
            _remove_tree(path)
        else:
            try:
                os.unlink(path)
            except PermissionError:
                os.chmod(path, stat.S_IWRITE | stat.S_IREAD)  # read-only on Windows
                os.unlink(path)
    os.rmdir(root)


def apply(
    result: dict[str, Any], home: Path | None = None, at: float | None = None
) -> dict[str, Any]:
    """Carry out a plan made by `plan`. Returns what was actually removed.

    The planner is asked again first, with the plan's own policy and its time or the
    time of applying, whichever is earlier, and only what both the plan and the planner
    name is removed. `at` is the time of applying, which is now unless given: a plan
    that claims to be from the future does not make anything older than it is. A run
    that is active again is
    skipped, a name that leads outside its directory is skipped, and a link is never
    followed. Each run records what was removed from it, in its checkpoint
    manifest and as one `gc` event.

    Each run, and each entry of the trash, is dealt with under the store's lock: with
    it held the run is read again, the planner is asked about that run once more, with
    what every run declares as its inputs read afresh, and only then is anything of it
    removed. A forced import, `tt rm`, `tt restore`, `tt pull`, a run starting or being
    resumed and a run declaring a checkpoint as its input take the same lock, so none
    of them falls between the decision and the deletion. The lock is let go between
    runs so that a large cleanup does not hold the others up. A run or entry for which
    the lock cannot be had is skipped.
    """
    home = Path(home) if home is not None else tt_home()
    runs_root = runs_dir(home)
    resolved_runs = _resolved(runs_root)
    done: dict[str, Any] = {
        "checkpoints": 0,
        "temporary_files": 0,
        "trash": 0,
        "bytes": 0,
        "projects": {},
        "skipped": [],
    }

    def skip(what: dict[str, Any], why: str) -> None:
        done["skipped"].append({**what, "why": why})

    # A plan is a file that anything may have written. It is trusted for nothing but the
    # wish to remove: the planner is asked again, with the plan's own policy and time, and
    # only what both name is removed. A run or a file under a name the planner does not
    # use (another spelling of a directory, a file the planner keeps) is in no fresh plan.
    applied = now() if at is None else at
    fresh = _planned_again(result, home, applied)
    # The time ages are judged from: the plan's, and never later than this clock's.
    judged = None
    if _finite(result.get("at")) and _finite(applied):
        judged = min(float(result["at"]), float(applied))
    agreed = {run["run_id"]: run for run in fresh["runs"]} if fresh else {}
    policy = Policy(**result["policy"]) if fresh else None
    lineage_read: dict[str, Any] = {}
    # What one entry keeps protects only that entry's removals, so a run that a plan
    # names twice (in any letters) is left alone: the planner never writes such a plan.
    names = [str(run.get("run_id")).casefold() for run in result.get("runs", [])]
    for run in result.get("runs", []):
        root = safe_join(runs_root, run.get("run_id"))
        if root is None:
            skip({"run_id": run.get("run_id")}, "not a run id")
            continue
        if names.count(str(run.get("run_id")).casefold()) > 1:
            skip({"run_id": run.get("run_id")}, "named more than once in the plan")
            continue
        try:
            with store_lock(home):
                listed = RunReader(root)
                if _plain_dir(runs_root) is None:
                    skip(
                        {"run_id": run.get("run_id")},
                        "the runs directory is a link, not a directory",
                    )
                    continue
                reader = _own_directory(listed, resolved_runs) or _frozen(listed)
                if not isinstance(reader, str) and (
                    reader.state() not in ENDED_STATES or run_being_written(reader.status())
                ):
                    reader = "the run is active again"
                if isinstance(reader, str):
                    skip({"run_id": listed.id}, reader)
                    continue
                removed = []
                freed = 0
                # Read before anything is removed: removing rewrites the manifest.
                recorded = _recorded(reader)
                if recorded is None:
                    skip({"run_id": reader.id}, "the manifest is not followed")
                    continue
                again = agreed.get(run.get("run_id"))
                may_go = {item["file"] for item in again["checkpoints"]} if again else set()
                may_sweep = {item["file"] for item in again["temporary"]} if again else set()
                project = reader.meta().get("project")
                project = project if isinstance(project, str) and project else "unsorted"
                if policy is not None and policy.project is not None and project != policy.project:
                    # Replaced, since the first asking, by a run of another project.
                    skip({"run_id": reader.id}, "the run is in another project now")
                    continue
                if again and policy is not None and judged is not None:
                    # Asked once more, of this run alone, from the reading just made of it and
                    # with the lock held: what a run declared, or a pull brought, since the first
                    # asking counts.
                    declared, unread_lineage = _declared_hashes(home, lineage_read)
                    cutoff = judged - policy.older_than_days * _DAY
                    protected = None if unread_lineage else declared
                    latest = _plan_run(reader, policy, protected, cutoff, judged)
                    may_go &= {item["file"] for item in latest["checkpoints"]}
                    may_sweep &= {item["file"] for item in latest["temporary"]}
                manifest_file = reader.paths.checkpoint_manifest
                if may_go and not _writable(manifest_file):
                    # A removal that cannot be written down is not made.
                    skip({"run_id": reader.id}, "its manifest cannot be written")
                    continue
                # What the plan says is kept is found on disk again, and nothing that is the same
                # file as one of those is removed, whatever name the plan gives it.
                held: set[Any] = set()
                unread = False
                for item in run.get("kept", []):
                    path = safe_join(reader.paths.checkpoints_dir, item.get("file"))
                    if path is None:
                        unread = True
                    else:
                        held |= _identities(path)
                if unread:
                    # Which file that entry keeps cannot be told, so nothing of this run is removed.
                    skip({"run_id": reader.id}, "the plan keeps a name that is not followed")
                    continue
                for item in run.get("checkpoints", []):
                    path = safe_join(reader.paths.checkpoints_dir, item.get("file"))
                    info = _plain_file(path) if path is not None else None
                    if info is None:
                        skip({"run_id": reader.id, "file": item.get("file")}, "not a regular file")
                        continue
                    if _identity(path, info) in held:
                        skip(
                            {"run_id": reader.id, "file": item.get("file")},
                            "the same file as a kept one",
                        )
                        continue
                    if item.get("file") not in may_go:
                        skip({"run_id": reader.id, "file": item.get("file")}, _NOT_NOW)
                        continue
                    try:
                        os.unlink(path)
                    except OSError as exc:
                        skip({"run_id": reader.id, "file": item["file"]}, type(exc).__name__)
                        continue
                    removed.append(item["file"])
                    freed += info.st_size
                if removed:
                    _drop_torn_tail(reader.paths.checkpoint_manifest)
                    manifest = JsonlWriter(reader.paths.checkpoint_manifest)
                    for name in removed:
                        manifest.append({"deleted": name, "t": now()})
                    manifest.flush()
                    JsonlWriter(reader.paths.events).write(
                        {"t": now(), "type": "gc", "files": removed, "bytes": freed}
                    )
                    project = done["projects"].setdefault(
                        run.get("project") or "unsorted", {"runs": 0, "checkpoints": 0, "bytes": 0}
                    )
                    project["runs"] += 1
                    project["checkpoints"] += len(removed)
                    project["bytes"] += freed
                    done["checkpoints"] += len(removed)
                    done["bytes"] += freed
                for item in run.get("temporary", []):
                    path = safe_join(root, item.get("file"))
                    info = _plain_file(path) if path is not None else None
                    if info is None or not path.name.endswith(".tmp"):
                        continue
                    if _identity(path, info) in recorded | held:
                        skip({"run_id": reader.id, "file": item.get("file")}, "a recorded file")
                        continue
                    if item.get("file") not in may_sweep:
                        skip({"run_id": reader.id, "file": item.get("file")}, _NOT_NOW)
                        continue
                    try:
                        os.unlink(path)
                    except OSError as exc:
                        skip({"run_id": reader.id, "file": item["file"]}, type(exc).__name__)
                        continue
                    done["temporary_files"] += 1
                    done["bytes"] += info.st_size
        except StoreBusy:
            skip({"run_id": run.get("run_id")}, _BUSY)

    trash = trash_dir(home)
    resolved_trash = _resolved(trash)
    may_empty = {item["name"] for item in fresh["trash"]} if fresh else set()
    for item in result.get("trash", []):
        name = item.get("name")
        path = safe_join(trash, name)
        # The trash itself has to be a plain directory, as the planner asks: through a
        # link, its entries would be directories somewhere else.
        if (
            path is None
            or path.parent != trash
            or _plain_dir(trash) is None
            or _plain_dir(path) is None
        ):
            skip({"trash": name}, "not a plain directory in the trash")
            continue
        resolved = _resolved(path)
        if resolved is None or resolved_trash is None or resolved.parent != resolved_trash:
            skip({"trash": name}, "not inside the trash")
            continue
        size = tree_size(path)
        try:
            with store_lock(home):
                # The lock `tt rm` and `tt restore` take is held: a run is never deleted while
                # one of them is moving it, and the name is not used again before the purge is
                # written down.
                changed = _trash_changed(path, item, judged)
                # Looked at again now that the lock is held: a link can be put there while waiting.
                if _plain_dir(trash) is None or _resolved(path) != resolved:
                    changed = "not a plain directory in the trash"
                if changed:
                    skip({"trash": name}, changed)
                    continue
                waited = _plain_dir(path)
                if (
                    name not in may_empty
                    or policy is None
                    or judged is None
                    or waited is None
                    or waited.st_mtime > judged - policy.trash_days * _DAY
                ):
                    skip({"trash": name}, _NOT_NOW)
                    continue
                try:
                    _remove_tree(path)
                except OSError as exc:
                    skip({"trash": name}, type(exc).__name__)
                    continue
                record_purged(home, name, size)
                done["trash"] += 1
                done["bytes"] += size
        except StoreBusy:
            skip({"trash": name}, _BUSY)
    return done


_NOT_NOW = "the planner would not remove it now"
_BUSY = "another tt command holds the store; try again shortly"


def _writable(path: Path) -> bool:
    """Whether a file that is there can be opened for writing. Asked by opening it: a
    permission bit does not tell on every system."""
    if _lstat(path) is None:
        return True
    try:
        with open(path, "r+b"):
            return True
    except OSError:
        return False


def _drop_torn_tail(path: Path) -> None:
    """Cut off what a crash left after a manifest's last line break, if it is not a record.

    Every reader passes such a piece over. Writing after it would close it with a line
    break and make it a whole line that is not JSON, which a later cleanup refuses to
    read past. A last piece that does read as a record is left: the writer closes it.
    """
    info = _lstat(path)
    if info is None or _is_link(info) or not stat.S_ISREG(info.st_mode):
        return
    try:
        # Read and cut through the one open file, so what is cut is what was read.
        with open(path, "r+b") as handle:
            data = handle.read()
            tail = data[data.rfind(b"\n") + 1 :]
            # The same reading as `_lines`: what that takes for a record stays.
            if not tail.strip():
                return
            try:
                json.loads(tail.strip())
            except (ValueError, RecursionError):
                handle.truncate(len(data) - len(tail))
    except OSError:
        return  # the writer that follows says so if the file cannot be written


def _planned_again(result: dict[str, Any], home: Path, applied: float) -> dict[str, Any] | None:
    """The plan the planner makes now from the given plan's own policy and time, or None
    when the plan does not say how it was made. Then nothing is agreed and nothing goes.

    The time is the plan's, so that what has aged since is not added to it, but never
    later than the time of applying: ages are measured on this machine's clock, not on
    what a plan says the time is.
    """
    at = result.get("at")
    if not _finite(at) or not _finite(applied):
        return None
    try:
        policy = Policy(**result["policy"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return plan(home, policy, min(float(at), float(applied)))


def _trash_changed(path: Path, item: dict[str, Any], at: float | None) -> str | None:
    """Why the directory under this name may not be the one the plan chose, or None.

    Between `plan` and `apply` a run can be restored and another put in the
    trash under the same name. That one has not waited its days. A plan that does not
    say how long its entry had waited leaves that unknown, and then it stays.
    """
    age = item.get("age_days")
    info = _plain_dir(path)
    if info is None:
        return "not a plain directory in the trash"
    if at is None or not _finite(age) or age < 0:
        return "the plan does not say how long it had waited"
    if info.st_mtime > at - age * _DAY + 1.0:
        return "it came to the trash after the plan was made"
    return None
