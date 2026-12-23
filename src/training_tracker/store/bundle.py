"""Portable run bundles: `tt export` and `tt import`. See ARCHITECTURE.md §11.

A bundle is a zip of one run directory. It lets a run made elsewhere, such as
on Kaggle, land in the local store beside local runs.

A bundle is made to be handed to someone else, so by default an export leaves
out or rewrites whatever identifies the machine it was made on. A bundle that
arrives was written by someone else, so an import checks every name before it
writes anything and marks the run, and nothing the run recorded is executed.
"""

from __future__ import annotations

import getpass
import json
import os
import re
import shutil
import socket
import tempfile
import zipfile
import zlib
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from .._util import (
    atomic_write_json,
    is_link,
    is_windows_device,
    json_line,
    json_safe,
    now,
    private_mkdir,
    read_json,
    read_jsonl,
    safe_join,
    warn,
)
from ..paths import ensure_store, runs_dir, staging_dir, tt_home
from . import trash
from .layout import RunPaths, valid_run_id
from .reader import RunReader, run_being_written
from .shareable import (
    LOCAL_STATUS_KEYS,
    is_absolute_path,
    shareable_launch,
    shareable_provenance,
    shareable_status,
    without_paths,
)

_PREFIX = "run/"

# What replaces a user name, host name or local path that an export finds.
REDACTED = "<redacted>"
# The same inside the name of a file, where `<` and `>` are not allowed on
# Windows, and in the manifest fields that hold such a name.
_REDACTED_IN_NAMES = "redacted"
_FILE_NAME_KEYS = ("file", "deleted")

# Limits on a bundle being imported. It is someone else's zip file.
MAX_BUNDLE_BYTES = 4 * 1024**3
MAX_BUNDLE_MEMBERS = 100_000
_MAX_RUN_JSON_BYTES = 1024**2

_LOGS = ("stdout.log", "stderr.log", "supervisor.log")

_SEPARATOR = re.compile(r"[\\/]")
_ANY_SEPARATORS = r"[\\/]+"

# --- export: field-by-field rules ---------------------------------------------
#
# The rules themselves are in `shareable.py`, which the dashboard API applies too.

_DOCUMENT_RULES: dict[str, Callable[[Any], dict[str, Any]]] = {
    "provenance.json": shareable_provenance,
    "launch.json": shareable_launch,
    "status.json": shareable_status,
    # Config values are kept, except that an absolute path in one is cut down.
    "config.json": without_paths,
}


# --- export: the final pass -----------------------------------------------------


def _path_pattern(path: str, below_root: int, ignore_case: bool) -> str | None:
    """Regex for a local path, or None if the path is too short to be worth hiding.

    Components may be joined by any run of either slash, so the pattern also
    finds the path with forward slashes and inside JSON, where a backslash is
    written twice.
    """
    parts = [part for part in _SEPARATOR.split(path) if part]
    named = parts[1:] if parts and parts[0].endswith(":") else parts
    if len(named) < below_root:
        return None
    body = _ANY_SEPARATORS.join(re.escape(part) for part in parts)
    if path[0] in "/\\":
        body = _ANY_SEPARATORS + body
    return f"(?i:{body})" if ignore_case else body


class _Scrubber:
    """Replaces user names, host names and local paths wherever they still appear."""

    def __init__(self, patterns: Iterable[str]) -> None:
        # Longest first: at one position the whole path goes, not a part of it.
        ordered = sorted(set(patterns), key=len, reverse=True)
        self._pattern = re.compile("|".join(ordered)) if ordered else None
        # A JSON file may spell a non-ASCII character as an escape, so its raw
        # text cannot be searched for one; then every JSON value is looked at.
        self._search_raw = all(pattern.isascii() for pattern in ordered)

    def text(self, text: str) -> str:
        return self._pattern.sub(REDACTED, text) if self._pattern else text

    def name(self, name: str) -> str:
        """A file name, scrubbed with a marker that is itself allowed in a file name."""
        return self._pattern.sub(_REDACTED_IN_NAMES, name) if self._pattern else name

    def value(self, value: Any) -> Any:
        """A JSON value with every string in it, keys included, scrubbed."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, dict):
            out = {}
            for key, item in value.items():
                # A manifest names a file of the bundle; it is renamed the same way.
                names_a_file = key in _FILE_NAME_KEYS and isinstance(item, str)
                clean_key = self.text(key) if isinstance(key, str) else key
                out[clean_key] = self.name(item) if names_a_file else self.value(item)
            return out
        return value

    def json_text(self, text: str, indent: int | None = None) -> str:
        """One JSON document, scrubbed value by value so that it stays valid JSON.

        Text that does not parse is scrubbed as plain text instead.
        """
        if self._pattern is None or (self._search_raw and not self._pattern.search(text)):
            return text
        try:
            data = json.loads(text)
            cleaned = self.value(data)
        except (ValueError, RecursionError):
            return self.text(text)
        if cleaned == data:
            return text
        if indent is None:
            return json.dumps(cleaned, separators=(",", ":"), default=str)
        return json.dumps(cleaned, indent=indent, default=str)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _local_scrubber(reader: RunReader) -> _Scrubber:
    """A scrubber for what identifies this machine and the one the run was recorded on."""
    windows = os.name == "nt"
    local = _as_dict(_as_dict(reader.provenance()).get("local"))
    patterns: list[str] = []

    try:
        users = [getpass.getuser()]
    except Exception:  # noqa: BLE001 - no user name can be worked out; nothing to hide
        users = []
    for user in [*users, local.get("user")]:
        # A one- or two-letter name would be replaced inside ordinary words.
        if isinstance(user, str) and len(user) >= 3:
            patterns.append(f"(?i:{re.escape(user)})" if windows else re.escape(user))
    for host in (socket.gethostname(), local.get("host"), _as_dict(reader.status()).get("host")):
        if isinstance(host, str) and host:
            patterns.append(f"(?i:{re.escape(host)})")

    def add_path(path: Any, below_root: int) -> None:
        if not path:
            return
        variants = [str(path)]
        try:
            variants.append(str(Path(path).resolve()))
        except (OSError, RuntimeError, ValueError):
            pass
        for variant in variants:
            # A relative path is an ordinary string; hiding it would hide too much.
            absolute = is_absolute_path(variant)
            pattern = _path_pattern(variant, below_root, windows) if absolute else None
            if pattern:
                patterns.append(pattern)

    home = store = None
    try:
        home, store = Path.home(), tt_home()
    except RuntimeError:  # no home directory can be worked out
        pass
    add_path(home, 1)
    # Other local places: the store, and where the run says it was started.
    # One directory below a root, such as /app, is too common a string to hide.
    root = reader.paths.root
    for path in (
        store,
        root.parent.parent if root.parent.name == "runs" else None,
        root,
        local.get("cwd"),
        local.get("git_root"),
        local.get("prefix"),
        _as_dict(reader.launch()).get("cwd"),
    ):
        if isinstance(path, (str, Path)):
            add_path(path, 2)
    return _Scrubber(patterns)


def _is_text(path: Path) -> bool:
    """True if the file has no NUL byte, which is how text is told from binary here."""
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            if b"\x00" in block:
                return False
    return True


def _write_scrubbed(
    archive: zipfile.ZipFile, path: Path, name: str, scrub: Callable[[str], str]
) -> None:
    """Add a text file to the archive line by line, passing each line through `scrub`."""
    info = zipfile.ZipInfo.from_file(path, name)
    info.compress_type = zipfile.ZIP_DEFLATED
    large = info.file_size > 1 << 30
    with open(path, "rb") as source, archive.open(info, "w", force_zip64=large) as target:
        for raw in source:
            # surrogateescape: bytes that are not UTF-8 pass through unchanged.
            line = raw.decode("utf-8", errors="surrogateescape")
            body = line.rstrip("\r\n")
            cleaned = scrub(body) + line[len(body) :]
            target.write(cleaned.encode("utf-8", errors="surrogateescape"))


def _dump(data: Any) -> str:
    return json.dumps(data, indent=2, default=str) + "\n"


def export_run(
    reader: RunReader,
    destination: Path | None = None,
    include_checkpoints: bool = False,
    include_patch: bool = False,
    keep_local: bool = False,
    include_logs: bool = False,
    include_packages: bool = False,
) -> Path:
    """Write a zip of the run. With the defaults it holds nothing that names this machine.

    Always left out: `control/`, temporary files, and any file `import_run`
    would refuse by name, such as a `.git` directory. Left out unless asked for:
    checkpoints and analysis dictionaries (`include_checkpoints`, for size and
    because learned weights can retain training information), the uncommitted diff
    `artifacts/dirty.patch` (`include_patch`), and `stdout.log` and
    `stderr.log` (`include_logs`), because output and tracebacks are full of
    local paths.

    Unless `keep_local` is set, these files are rewritten on their way in.
    The first three follow the rules in `shareable.py`, which are also what
    the dashboard API applies:

    - `provenance.json`: the `local` block is dropped. `env_vars` loses
      `TT_HOME`, `TT_RUN_DIR`, `VIRTUAL_ENV` and every other value that is an
      absolute path. `environment.launched_as` keeps only its `kind` and a
      `name` without a directory part. `environment.name` and
      `config_sources.config_file` are cut to their last component. In
      `command.argv` absolute paths are cut to their last component and
      credential values become `<redacted>`.
    - `launch.json`: `cwd` is dropped, `environment` keeps only `kind` and
      `name`, and `command` is treated like `command.argv` above.
    - `status.json`: `host`, `pid`, `supervisor_pid`, `failure.stderr` and
      `failure.traceback` are dropped.
    - `events.jsonl`: the `command` field is dropped from every event.
    - `annotations.jsonl`: one record with the current tags, note and archive
      flag replaces the history of edits, so replaced notes are not shared.

    Then, as a safety net for whatever those rules miss, every text file going
    into the bundle is searched for the current user name (if it has at least
    three characters), the host name, the home directory and the store, and for
    the user, host and directories the run itself recorded. Each occurrence
    becomes `<redacted>`. Paths are matched with either kind of slash, and
    without regard to case on Windows. This is deliberately blunt: a user
    called `val` turns the metric `val/loss` into `<redacted>/loss`. The names
    of the files are searched as well, and there, and in the `file` field of a
    manifest, the replacement is `redacted`, which a file name may contain.

    Not searched: binary files (anything containing a NUL byte, such as images
    and exported models) and checkpoint files. Configuration values and
    artifacts are otherwise exported as they are, so look at them before
    sharing a bundle if they could hold something private.

    Package lists become counts unless `include_packages=True`, including
    with `keep_local=True`. The latter turns off all other rewriting and
    keeps paths, user and host. It does not add logs, diff or checkpoints.
    """
    root = reader.paths.root
    destination = Path(destination) if destination else Path.cwd() / f"{reader.id}.ttrun.zip"
    if destination.is_dir():
        destination = destination / f"{reader.id}.ttrun.zip"
    scrubber = None if keep_local else _local_scrubber(reader)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            # A link inside a run can point anywhere on the machine; what it points at is
            # not part of the run and must not leave in the bundle.
            if is_link(os.lstat(path)) or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            # A file can be named after the machine: TensorBoard does that.
            name = _PREFIX + (scrubber.name(rel) if scrubber else rel)
            if rel.startswith("control/") or rel.endswith(".tmp"):
                continue
            if _unsafe_path(rel.split("/")):
                # An import would refuse the whole bundle for this one name.
                warn(f"left {rel} out of the bundle: a bundle may not hold a file of that name")
                continue
            dictionary = rel.startswith("artifacts/analysis/") and path.name == "dictionary.pt"
            # Recorded activations are what the model made of the probe inputs: like weights,
            # they can give training data away.
            derived = dictionary or rel.startswith("artifacts/activations/")
            if (rel.startswith("checkpoints/") or derived) and not include_checkpoints:
                continue
            if rel == "artifacts/dirty.patch" and not include_patch:
                continue
            if rel in _LOGS and not include_logs:
                continue
            if rel == "provenance.json" and not include_packages:
                data = read_json(path)
                if isinstance(data, dict):
                    if scrubber is not None:
                        data = scrubber.value(shareable_provenance(data))
                    else:
                        # Keeping local details does not opt into private package names.
                        environment = data.get("environment")
                        if isinstance(environment, dict) and "packages" in environment:
                            environment = dict(environment)
                            packages = environment.pop("packages")
                            environment["package_count"] = (
                                len(packages) if isinstance(packages, list) else 0
                            )
                            data = {**data, "environment": environment}
                    archive.writestr(name, _dump(data))
            elif scrubber is None:
                archive.write(path, name)
            elif rel in _DOCUMENT_RULES:
                data = read_json(path)
                # A file that cannot be read as an object cannot be cleaned, so it stays out.
                if isinstance(data, dict):
                    cleaned = (
                        shareable_provenance(data, include_packages=True)
                        if rel == "provenance.json"
                        else _DOCUMENT_RULES[rel](data)
                    )
                    archive.writestr(name, _dump(scrubber.value(cleaned)))
            elif rel == "events.jsonl":
                lines = []
                for event in read_jsonl(path):
                    if isinstance(event, dict):
                        event.pop("command", None)
                        event = without_paths(event)
                    lines.append(json.dumps(scrubber.value(event), separators=(",", ":")))
                archive.writestr(name, "".join(line + "\n" for line in lines))
            elif rel == "annotations.jsonl":
                current = scrubber.value({"t": now(), **reader.annotations()})
                # Tags come from run.json, where 1e309 reads as infinity, which JSON cannot hold.
                archive.writestr(name, json_line(json_safe(current)) + "\n")
            elif rel.startswith("checkpoints/") and rel != "checkpoints/manifest.jsonl":
                archive.write(path, name)
            elif not _is_text(path):
                archive.write(path, name)
            elif rel.endswith(".jsonl"):
                _write_scrubbed(archive, path, name, scrubber.json_text)
            elif rel.endswith(".json"):
                text = path.read_bytes().decode("utf-8", errors="surrogateescape")
                cleaned = scrubber.json_text(text, indent=2)
                archive.writestr(name, cleaned.encode("utf-8", errors="surrogateescape"))
            else:
                _write_scrubbed(archive, path, name, scrubber.text)
    return destination


# --- import -------------------------------------------------------------------


def _bundle_run_id(archive: zipfile.ZipFile, label: str) -> str:
    try:
        info = archive.getinfo(_PREFIX + "run.json")
    except KeyError:
        raise ValueError(f"{label} is not a run bundle (no run.json)") from None
    if info.file_size > _MAX_RUN_JSON_BYTES:
        raise ValueError(f"{label} is not a run bundle (run.json is too large)")
    try:
        # The size above is what the archive says of itself. The read is bounded too, so a
        # member that unpacks to far more than it declares cannot fill memory.
        with archive.open(info) as source:
            raw = source.read(_MAX_RUN_JSON_BYTES + 1)
        if len(raw) > _MAX_RUN_JSON_BYTES:
            raise ValueError(f"{label} is not a run bundle (run.json is too large)")
        meta = json.loads(raw)
    except ValueError as exc:
        if "too large" in str(exc):
            raise
        meta = None
    run_id = meta.get("id") if isinstance(meta, dict) else None
    # The id becomes a directory name, so only the shape `new_run_id()` makes is accepted.
    if not valid_run_id(run_id):
        raise ValueError(f"{label} has an invalid run id")
    return run_id


# Mac disks in the older HFS+ format leave these out when they compare names, so that `HEAD`
# with one inside opens `HEAD`. They are invisible, and git refuses `.git` with them too.
_IGNORED_BY_HFS = frozenset(
    chr(code)
    for first, last in ((0x200C, 0x200F), (0x202A, 0x202E), (0x206A, 0x206F), (0xFEFF, 0xFEFF))
    for code in range(first, last + 1)
)


def _unsafe_part(part: str) -> bool:
    """True for a path component that could leave the run directory or name a device.

    Also true for a git directory. Git runs the hooks and helper programs that
    a repository's own configuration names, and a shell prompt may run git as
    soon as someone changes into the run directory.
    """
    return (
        part in ("", ".", "..")
        or ":" in part  # a drive letter, or an alternate data stream
        or "\\" in part
        or part != part.rstrip(". ")  # Windows drops these, so the name would land elsewhere
        or any(ord(char) < 32 or 127 <= ord(char) < 160 for char in part)  # drives a terminal
        or not _IGNORED_BY_HFS.isdisjoint(part)
        or is_windows_device(part)
        or part.lower() in (".git", "git~1")  # the second is its short name on Windows
    )


def _unsafe_path(parts: Sequence[str]) -> bool:
    """True for a path inside a run that has an unsafe component, or is a file named `HEAD`.

    Git takes any directory that holds `HEAD`, `objects/` and `refs/` for a repository,
    whatever its name, and then does what the `config` beside them says. It asks for
    `HEAD` first, so a run without a file of that name cannot be one. A directory may be
    called `head`, as a model's part can be.
    """
    return any(_unsafe_part(part) for part in parts) or parts[-1].lower() == "head"


def _checked_members(infos: list[zipfile.ZipInfo]) -> list[tuple[zipfile.ZipInfo, tuple[str, ...]]]:
    """The files of the run in a bundle, each with its path inside the run directory.

    Raises ValueError for a name that could land outside the run directory.
    Every name is checked before anything is written, so a bad bundle leaves
    no trace. Entries outside `run/` are not part of the run and are skipped.
    """
    members = []
    seen: set[tuple[str, ...]] = set()
    for info in infos:
        # zipfile turns backslashes into slashes on Windows and cuts a name at a
        # NUL, so the name is judged as the bundle wrote it.
        if "\\" in info.orig_filename or "\x00" in info.orig_filename:
            raise ValueError(f"unsafe path in bundle: {info.orig_filename!r}")
        if not info.filename.startswith(_PREFIX) or info.filename.endswith("/"):
            continue
        parts = tuple(info.filename[len(_PREFIX) :].split("/"))
        if _unsafe_path(parts):
            raise ValueError(f"unsafe path in bundle: {info.filename!r}")
        # Folded: `run.json` and `RUN.JSON` are one file where case is not kept, and the
        # second would replace the one that was checked.
        folded = tuple(part.casefold() for part in parts)
        if folded in seen:
            raise ValueError(f"unsafe bundle: {info.filename!r} is listed twice")
        seen.add(folded)
        members.append((info, parts))
    return members


def _mark_imported(paths: RunPaths) -> None:
    """Mark the run as imported, and take away what it could have executed.

    `launch.json` loses the environment and working directory it recorded, and
    its command is kept for reading only, under another name. After this,
    resuming or analysing the run cannot start a program the bundle chose.
    """
    launch = _as_dict(read_json(paths.launch_json))
    launch.pop("environment", None)
    launch.pop("cwd", None)
    command = launch.pop("command", None)
    if command is not None:
        launch["recorded_command"] = command
    launch["imported"] = True
    atomic_write_json(paths.launch_json, launch)

    # Process ids and a host name from another machine mean nothing here, and
    # must not be compared with the processes of this one.
    status = read_json(paths.status_json)
    if isinstance(status, dict) and any(key in status for key in LOCAL_STATUS_KEYS):
        atomic_write_json(
            paths.status_json, {k: v for k, v in status.items() if k not in LOCAL_STATUS_KEYS}
        )


def _record_import(paths: RunPaths, bundle_name: str, replaced: str | None = None) -> None:
    """Write down that the run came from a bundle, and what it took the place of.

    `replaced` is the name, in the trash, of the copy that was in the store
    before a forced import. The event is the only place that links the two.
    """
    paths.ensure()
    event: dict[str, Any] = {"t": now(), "type": "imported", "bundle": bundle_name}
    if replaced is not None:
        event["replaced"] = replaced
    with open(paths.annotations, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json_line({"t": now(), "add_tags": ["imported"]}) + "\n")
    with open(paths.events, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json_line(event) + "\n")


def _present(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _being_written(reader: RunReader) -> bool:
    """Whether a process recorded for the run is alive now, so that it may write again."""
    return run_being_written(reader.status())


def import_run(bundle: Path, home: Path | None = None, force: bool = False) -> RunReader:
    """Add a bundle to the local store and return the imported run.

    A bundle is not trusted. It is refused, before anything is written, if its
    run id is not shaped like one, if any member name is absolute, contains
    `..`, a colon, a backslash, a Windows device name or a `.git` directory or
    is a file called `HEAD`, if it has more than `MAX_BUNDLE_MEMBERS` members, or
    if it would unpack to more than `MAX_BUNDLE_BYTES`. Refusals raise ValueError.

    The imported run is marked: `launch.json` gets `"imported": true` and loses
    `environment` and `cwd`, and its `command` moves to `recorded_command`.
    `RunReader.is_imported()` reports the mark. Checkpoints in a bundle are
    still someone else's files: load them with `weights_only=True` only.

    With `force`, a run of the same id that is in the store already is moved
    to the trash whole, and the `imported` event of the new copy names it
    under `replaced`. `tt restore` brings it back (see `store/trash.py`).
    """
    bundle = Path(bundle)
    label = bundle.name
    try:
        with zipfile.ZipFile(bundle) as archive:
            infos = archive.infolist()
            if len(infos) > MAX_BUNDLE_MEMBERS:
                raise ValueError(f"{label} has more than {MAX_BUNDLE_MEMBERS} members")
            if sum(info.file_size for info in infos) > MAX_BUNDLE_BYTES:
                raise ValueError(f"{label} would unpack to more than {MAX_BUNDLE_BYTES} bytes")
            run_id = _bundle_run_id(archive, label)
            target = safe_join(runs_dir(home), run_id)
            if target is None:
                raise ValueError(f"{label} has an invalid run id")
            if target.exists() and not force:
                raise FileExistsError(f"run {run_id} is already in the store (use --force)")
            members = _checked_members(infos)

            ensure_store(home)
            private_mkdir(target.parent)
            # The bundle is unpacked into a new, private directory outside
            # `runs/`, marked there, and only then moved into place. Until the
            # mark is written the directory holds the command the bundle
            # recorded, so it must never be somewhere a run is looked for, and
            # nothing of a bundle that fails part of the way in may stay.
            staging_root = staging_dir(home)
            private_mkdir(staging_root)
            staging = Path(tempfile.mkdtemp(prefix="import-", dir=staging_root))
            try:
                paths = RunPaths(staging)
                unpacked = 0
                for info, parts in members:
                    out = staging.joinpath(*parts)
                    private_mkdir(out.parent)
                    with archive.open(info) as source, open(out, "wb") as sink:
                        # Counted as it is written: the declared sizes were checked above,
                        # and a forged header must not be what bounds the disk.
                        while chunk := source.read(1024 * 1024):
                            unpacked += len(chunk)
                            if unpacked > MAX_BUNDLE_BYTES:
                                raise ValueError(
                                    f"{label} would unpack to more than {MAX_BUNDLE_BYTES} bytes"
                                )
                            sink.write(chunk)
                _mark_imported(paths)
                # Unpacking can take minutes and needs no lock. The lock is for
                # the moves alone, and what is in the store is looked at again
                # under it: another command may have changed that meanwhile.
                with trash.store_lock(home):
                    if _present(target) and not force:
                        raise FileExistsError(f"run {run_id} is already in the store (use --force)")
                    # A run that is still being written cannot be displaced: its process
                    # writes by path, so its next records would land in the bundle's copy.
                    # `tt restore` refuses for the same reason.
                    if _present(target) and _being_written(RunReader(target)):
                        raise FileExistsError(f"run {run_id} is still running; stop it first")
                    # --force over a run that is here already. That run leaves
                    # whole, for the trash, where `tt rm` would have put it:
                    # nothing of it is mixed with the bundle's files, and
                    # `tt restore` can bring it back.
                    replaced = trash.free_slot(home, run_id) if _present(target) else None
                    _record_import(paths, label, replaced.name if replaced else None)
                    moved = False
                    try:
                        if replaced is not None:
                            target.rename(replaced)
                            moved = True
                        staging.rename(target)
                    except BaseException:
                        if moved and not _present(target):
                            replaced.rename(target)
                        raise
                    if replaced is not None:
                        trash.record_trashed(home, replaced, run_id, "import")
            finally:
                shutil.rmtree(staging, ignore_errors=True)

    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError) as exc:
        # Not a zip, a damaged one, or one that is encrypted or oddly compressed.
        raise ValueError(f"{label} cannot be read as a run bundle: {exc}") from None
    return RunReader(target)
