"""The trash: where a run goes when it leaves `runs/`, and how it comes back.

Standard library only.

`tt rm` and a forced import do not delete a run. They move its directory to
`<store>/trash/`, and `tt restore` moves it back. Four rules hold throughout:

- A run is moved whole, by one rename of its directory, so it is always in
  exactly one place and never half in two. Where two renames are needed (a
  restore over a run that is in the store), the first is undone if the second
  fails.
- Nothing a run recorded is rewritten. A run that comes back is the files that
  left, with one `restored` event added at the end of its event log.
- When a run enters the trash its record files are sealed: the size and
  SHA-256 of each is written down. A restore checks the seal first, so a run
  whose record changed while it lay in the trash is not brought back without
  being asked for.
- Every move is one line in `<store>/journal.jsonl`, which is only ever
  appended to.

One lock, `<store>/journal.lock`, is held for each of these moves, and by
`tt gc` while it deletes from the trash, so that two commands never move or
delete the same directory at once.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import stat
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .._util import is_link, json_line, now, private_mkdir, read_jsonl, safe_join, sha256_file, warn
from ..paths import runs_dir, trash_dir, tt_home
from .layout import valid_run_id
from .reader import RunAmbiguous, RunNotFound, RunReader, is_run_dir, run_being_written
from .writer import JsonlWriter

JOURNAL_NAME = "journal.jsonl"
LOCK_NAME = "journal.lock"
# Every move here is a rename and a few small writes; ten seconds only passes
# when another command is hashing a large log or deleting a large run.
LOCK_TIMEOUT_S = 10.0

# Checkpoint and artifact files can be gigabytes, and their manifests already
# hold a hash of each, which `tt verify` checks. The seal covers them by name
# and size only, and hashes everything else.
_PAYLOAD_DIRS = ("checkpoints", "artifacts")
_MANIFEST = "manifest.jsonl"

# Why a run is in the trash, as the journal records it.
REASONS = {
    "rm": "removed with tt rm",
    "import": "replaced by tt import --force",
    "restore": "replaced by tt restore --force",
}


class StoreBusy(TimeoutError):
    """Another command held the lock for longer than the time allowed."""


class TrashChanged(ValueError):
    """A run's record no longer matches the seal taken when it entered the trash."""

    def __init__(self, name: str, changes: list[str]) -> None:
        self.name = name
        self.changes = changes
        super().__init__(
            f"{name} changed while it was in the trash ({len(changes)} difference(s)); "
            "--allow-changed restores it as it is now"
        )


def journal_path(home: Path | None = None) -> Path:
    return (home or tt_home()) / JOURNAL_NAME


# --- the lock ------------------------------------------------------------------------------


def _try_lock(fd: int) -> bool | None:
    """True if the lock was taken, False if another holds it, None if it cannot be asked for.

    The lock is the operating system's, on the open file: it goes when the
    process does, so a command that was killed never leaves the store locked.
    """
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as exc:
        held = (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK)
        # Anything else means this filesystem has no such locks. The renames
        # are still single steps there; only the waiting for each other is lost.
        return False if exc.errno in held else None


def _unlock(fd: int) -> None:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass  # closing the file releases it as well


@contextlib.contextmanager
def store_lock(home: Path | None = None, timeout: float = LOCK_TIMEOUT_S) -> Iterator[None]:
    """Hold the store's lock for moving whole runs. Raises StoreBusy after `timeout` seconds.

    It is not re-entrant: a function that holds it must not call another that takes it.
    """
    root = Path(home) if home is not None else tt_home()
    private_mkdir(root)
    fd = os.open(root / LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o600)
    taken: bool | None = False
    try:
        deadline = time.monotonic() + timeout
        while True:
            taken = _try_lock(fd)
            if taken is not False:
                break
            if time.monotonic() >= deadline:
                raise StoreBusy(
                    "another tt command is moving runs in or out of the trash; try again shortly"
                )
            time.sleep(0.05)
        yield
    finally:
        if taken:
            _unlock(fd)
        os.close(fd)


@contextlib.contextmanager
def store_lock_if_free(home: Path | None = None, timeout: float = LOCK_TIMEOUT_S) -> Iterator[bool]:
    """Hold the store's lock if it can be had in time, and go on without it if not.

    For a write that a cleanup must not cross (a run becoming active again, a run
    declaring what it starts from) and that must still happen when the lock is busy.
    Yields whether the lock is held.
    """
    lock = store_lock(home, timeout)
    try:
        lock.__enter__()
    except (OSError, StoreBusy):
        lock = None
    try:
        yield lock is not None
    finally:
        if lock is not None:
            lock.__exit__(None, None, None)


def run_store(root: Path) -> Path | None:
    """The store a run directory is in, or None for one that is kept somewhere else."""
    place = Path(os.path.abspath(root))
    if place.parent.name != "runs":
        return None
    home = place.parent.parent
    # A folder named `runs` is a common place for experiments. It is a store's only when
    # the directory above is the store in use, or already holds what a store keeps.
    if os.path.normcase(home) == os.path.normcase(os.path.abspath(tt_home())):
        return home
    marks = ("journal.jsonl", "journal.lock", "index.sqlite", "trash", "cache")
    return home if any(os.path.lexists(home / mark) for mark in marks) else None


@contextlib.contextmanager
def run_lock_if_free(root: Path, timeout: float = LOCK_TIMEOUT_S) -> Iterator[bool]:
    """`store_lock_if_free` for the store this run directory is in.

    A run directory given by `TT_RUN_DIR` may be anywhere. One that is in no store has no
    cleanup to keep clear of, and no lock file is made beside it.
    """
    home = run_store(root)
    if home is None:
        yield False
        return
    with store_lock_if_free(home, timeout) as held:
        yield held


# --- the journal ---------------------------------------------------------------------------


def _journal(home: Path | None, record: dict[str, Any]) -> None:
    """Add one line to the journal and ask the system to put it on the disk.

    A line that cannot be written is reported and not raised: the move it
    describes has happened already, and the run is where it should be.
    """
    path = journal_path(home)
    payload = (json_line(record) + "\n").encode("utf-8")
    try:
        private_mkdir(path.parent)
        with open(path, "a+b") as handle:
            # A crash can leave half a line. The next one starts on its own
            # line, so that only the half is lost to a reader.
            handle.seek(0, os.SEEK_END)
            if handle.tell():
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b"\n":
                    payload = b"\n" + payload
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        warn(f"cannot write to {path}: {exc}")


def journal(home: Path | None = None) -> list[dict[str, Any]]:
    """Every line of the journal, oldest first."""
    return [r for r in read_jsonl(journal_path(home)) if isinstance(r, dict)]


def _open_records(home: Path | None) -> dict[str, dict[str, Any]]:
    """For each name the journal says is in the trash, the line that put it there."""
    current: dict[str, dict[str, Any]] = {}
    for record in journal(home):
        name = record.get("trash")
        if not isinstance(name, str):
            continue
        if record.get("op") == "trashed":
            current[name] = record
        elif record.get("op") in ("restored", "purged"):
            current.pop(name, None)
    return current


# --- the seal ------------------------------------------------------------------------------


def _files(root: Path) -> Iterator[tuple[str, os.stat_result, Path]]:
    """Every regular file below `root`, by its path inside it. Links are not followed."""
    pending = [root]
    while pending:
        directory = pending.pop()
        for name in sorted(os.listdir(directory)):
            path = directory / name
            info = os.lstat(path)
            if is_link(info):
                continue
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif stat.S_ISREG(info.st_mode):
                yield path.relative_to(root).as_posix(), info, path


def seal(root: Path) -> dict[str, Any]:
    """What a run directory holds: a size and SHA-256 for each file of its record.

    Checkpoint and artifact files are summed up in one hash of their names and
    sizes. Their manifests are part of the record and are hashed like the rest.
    """
    records: dict[str, dict[str, Any]] = {}
    payload = hashlib.sha256()
    count = size = 0
    for rel, info, path in sorted(_files(root), key=lambda item: item[0]):
        top = rel.split("/", 1)[0]
        if top in _PAYLOAD_DIRS and rel != f"{top}/{_MANIFEST}":
            payload.update(f"{rel}\0{info.st_size}\n".encode("utf-8", "surrogateescape"))
            count += 1
            size += info.st_size
        else:
            records[rel] = {"size": info.st_size, "sha256": sha256_file(path)}
    return {
        "records": records,
        "payload": {"files": count, "bytes": size, "sha256": payload.hexdigest()},
    }


def seal_differences(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """What differs between two seals, one line for each file, in words."""
    before = expected.get("records")
    before = before if isinstance(before, dict) else {}
    after = actual.get("records") or {}
    changes = []
    for name in sorted(set(before) | set(after)):
        if name not in after:
            changes.append(f"{name}: missing")
        elif name not in before:
            changes.append(f"{name}: added")
        elif before[name] != after[name]:
            changes.append(f"{name}: changed")
    old, new = expected.get("payload"), actual.get("payload")
    if isinstance(old, dict) and old.get("sha256") != (new or {}).get("sha256"):
        changes.append("checkpoint and artifact files: names or sizes changed")
    return changes


# --- what is in the trash ------------------------------------------------------------------


def _run_id_of(name: str) -> str | None:
    """The run id of a name in the trash: the id itself, or the id with `.N` after it."""
    if valid_run_id(name):
        return name
    base, dot, count = name.rpartition(".")
    return base if dot and count.isdigit() and valid_run_id(base) else None


def _present(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def free_slot(home: Path | None, run_id: str) -> Path:
    """A name in the trash that nothing has: the run id, or the id with `.2`, `.3`... after it."""
    trash = trash_dir(home)
    private_mkdir(trash)
    slot, count = trash / run_id, 1
    while _present(slot):
        count += 1
        slot = trash / f"{run_id}.{count}"
    return slot


def entries(home: Path | None = None) -> list[dict[str, Any]]:
    """The runs in the trash, the one that has been there longest first.

    `trashed_at` is the time `tt gc` counts from. `why` and `sealed` come from
    the journal, and are None and False for a run that was put in the trash
    before there was one.
    """
    trash = trash_dir(home)
    try:
        names = sorted(os.listdir(trash))
    except OSError:
        return []
    recorded = _open_records(home)
    found = []
    for name in names:
        path = trash / name
        try:
            info = os.lstat(path)
        except OSError:
            continue
        if is_link(info) or not stat.S_ISDIR(info.st_mode):
            continue
        run_id = _run_id_of(name)
        restorable = run_id is not None and is_run_dir(path)
        meta = RunReader(path).meta() if restorable else {}
        record = recorded.get(name, {})
        why = record.get("why")
        found.append(
            {
                "name": name,
                "run_id": run_id,
                "run_name": meta.get("name") if isinstance(meta.get("name"), str) else None,
                "project": meta.get("project") if isinstance(meta.get("project"), str) else None,
                "trashed_at": info.st_mtime,
                "why": why if isinstance(why, str) else None,
                "sealed": isinstance(record.get("seal"), dict),
                "restorable": restorable,
            }
        )
    return sorted(found, key=lambda entry: (entry["trashed_at"], entry["name"]))


def find(ref: str, home: Path | None = None) -> dict[str, Any]:
    """One entry of the trash, by its exact name, a unique part of it, or a unique run name."""
    found = entries(home)
    exact = [entry for entry in found if entry["name"] == ref]
    if exact:
        return exact[0]
    matches = [
        entry
        for entry in found
        if entry["name"].startswith(ref)
        or entry["name"].endswith(ref)
        or (entry["run_id"] or "").endswith(ref)
    ]
    if not matches:
        matches = [entry for entry in found if entry["run_name"] == ref]
    if not matches:
        raise RunNotFound(f"nothing in the trash matches {ref!r}", hint="tt restore")
    if len(matches) > 1:
        names = ", ".join(entry["name"] for entry in matches[:5])
        raise RunAmbiguous(
            f"{ref!r} matches more than one run in the trash: {names}",
            candidates=[entry["name"] for entry in matches],
        )
    return matches[0]


class TrashedRun(RunReader):
    """A copy of a run that is in the trash, for reading only.

    Its id starts with `trash:`, so that in a comparison it cannot be taken
    for the run of the same id that is in the store.
    """

    @property
    def id(self) -> str:
        return f"trash:{self.paths.run_id}"


def reader(ref: str, home: Path | None = None) -> TrashedRun:
    """A copy in the trash as a run that can be read, found the way `find` finds it."""
    entry = find(ref, home)
    if not entry["restorable"]:
        raise LookupError(f"{entry['name']} in the trash is not a run directory")
    return TrashedRun(trash_dir(home) / entry["name"])


# --- moving --------------------------------------------------------------------------------


def _rename(source: Path, target: Path) -> None:
    try:
        source.rename(target)
    except OSError as exc:
        if exc.errno == errno.EXDEV:
            raise OSError(
                exc.errno,
                f"{source.parent} and {target.parent} are on different filesystems, "
                "so a run cannot be moved between them in one step",
            ) from None
        raise


def _sync_dirs(*directories: Path) -> None:
    """Ask the system to put the renames in these directories on the disk, where it can."""
    if os.name == "nt":
        return  # Windows cannot open a directory this way, and records renames itself
    for directory in directories:
        try:
            fd = os.open(directory, os.O_RDONLY)
        except OSError:
            continue
        try:
            os.fsync(fd)
        except OSError:
            pass
        finally:
            os.close(fd)


def record_trashed(home: Path | None, slot: Path, run_id: str, why: str) -> None:
    """Seal a run that has just been moved to the trash, and write the move down.

    The caller holds the lock and has made the move. The days `tt gc` waits are
    counted from now, whatever the directory's time was before.
    """
    try:
        os.utime(slot)
    except OSError:
        pass
    _sync_dirs(runs_dir(home), slot.parent)
    record: dict[str, Any] = {
        "t": now(),
        "op": "trashed",
        "run": run_id,
        "trash": slot.name,
        "why": why,
    }
    try:
        record["seal"] = seal(slot)
    except OSError as exc:
        warn(f"{slot.name} is in the trash, but its files could not be sealed: {exc}")
    _journal(home, record)


def record_purged(home: Path | None, name: str, freed: int) -> None:
    """Write down that `tt gc` deleted an entry of the trash for good."""
    _journal(
        home,
        {"t": now(), "op": "purged", "run": _run_id_of(name), "trash": name, "bytes": freed},
    )


class RunInUse(RuntimeError):
    """A run whose recorded process may still write to it is not moved."""


def move_to_trash(root: Path, why: str = "rm", home: Path | None = None) -> Path:
    """Move a run directory to the trash, whole, and return where it went.

    The name it gets is the run id, or the id with a number after it if a copy
    of the same run is in the trash already. Nothing in the trash is ever
    written over.
    """
    root = Path(root)
    with store_lock(home):
        # Asked again here, with the lock held: the caller's own check may be seconds old,
        # and a run can be resumed while this waited for the lock or sealed another run.
        if run_being_written(RunReader(root).status()):
            raise RunInUse(
                f"run {root.name} is still running; stop it first with `tt stop {root.name}`"
            )
        slot = free_slot(home, root.name)
        _rename(root, slot)
        record_trashed(home, slot, root.name, why)
    return slot


def restore(
    ref: str, home: Path | None = None, force: bool = False, allow_changed: bool = False
) -> dict[str, Any]:
    """Move a run from the trash back into the store and return what was done.

    The run's record is checked against the seal taken when it entered the
    trash. If it changed, TrashChanged is raised unless `allow_changed`; a run
    with no seal is restored and reported as not checked (`verified` is None).

    A run of the same id that is in the store stops the restore, with
    FileExistsError, unless `force`. Then the two change places: the copy in
    the store goes to the trash under a new name, which is returned as
    `replaced`. A run that is still running is never displaced.

    The run gets one `restored` event. Nothing else in it is written.
    """
    with store_lock(home):
        entry = find(ref, home)
        name, run_id = entry["name"], entry["run_id"]
        source = trash_dir(home) / name
        target = safe_join(runs_dir(home), run_id) if entry["restorable"] else None
        if target is None:
            raise ValueError(f"{name} in the trash is not a run directory")

        record = _open_records(home).get(name, {})
        verified: bool | None = None
        changes: list[str] = []
        if isinstance(record.get("seal"), dict):
            changes = seal_differences(record["seal"], seal(source))
            verified = not changes
            if changes and not allow_changed:
                raise TrashChanged(name, changes)

        displaced = None
        if _present(target):
            if not force:
                raise FileExistsError(
                    f"run {run_id} is in the store; --force swaps the two, "
                    "and the copy in the store goes to the trash"
                )
            present = RunReader(target)
            if present.state() == "running" or run_being_written(present.status()):
                raise RuntimeError(f"run {run_id} is still running; stop it first")
            displaced = free_slot(home, run_id)

        private_mkdir(target.parent)
        moved = False
        try:
            if displaced is not None:
                _rename(target, displaced)
                moved = True
            _rename(source, target)
        except BaseException:
            if moved and not _present(target):
                displaced.rename(target)
            raise
        _sync_dirs(target.parent, source.parent)
        if displaced is not None:
            record_trashed(home, displaced, run_id, "restore")

        when = now()
        trashed_at = record.get("t")
        event: dict[str, Any] = {
            "t": when,
            "type": "restored",
            "trash": name,
            "trashed_at": trashed_at if isinstance(trashed_at, (int, float)) else None,
            "why": entry["why"],
            "verified": verified,
        }
        if displaced is not None:
            event["replaced"] = displaced.name
        if changes:
            event["changed"] = changes[:50]
        JsonlWriter(RunReader(target).paths.events).write(event)
        _journal(
            home,
            {
                "t": when,
                "op": "restored",
                "run": run_id,
                "trash": name,
                "verified": verified,
                **({"replaced": displaced.name} if displaced is not None else {}),
            },
        )
    return {
        "run_id": run_id,
        "trash": name,
        "verified": verified,
        "changed": changes,
        "replaced": displaced.name if displaced is not None else None,
    }
