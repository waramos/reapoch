"""The environments the tracker created: the registry, the marker, listing and removal.

Standard library only.

Two records say that the tracker created an environment. The registry,
`envs.json` in the config directory, lists every one with its path. The marker,
`.tt-env.json` inside the environment's directory, says the same from the other
side. A directory is deleted only when both agree, so a path that was edited
into one of them, or a directory that was replaced by something else, is left
alone.
"""

from __future__ import annotations

import json
import math
import ntpath
import os
import posixpath
import re
import shutil
import stat
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from .. import settings
from .._util import atomic_write_json, is_link, warn
from ..launcher import envspec
from .model import MARKER_FILE, REGISTRY_FILE, TOOLS

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
CREATED_BY = "training-tracker"
_MAX_MARKER_BYTES = 64 * 1024
# What `pixi init` and the tracker put into a directory. Anything else in it is
# the user's, and then the manifest and lock file are theirs to keep too.
_PIXI_MANIFESTS = ("pixi.toml", "pixi.lock")
_PIXI_OWN = {".pixi", MARKER_FILE, ".gitignore", ".gitattributes", *_PIXI_MANIFESTS}
_WARNED: set[str] = set()


class Refused(ValueError):
    """A directory was not deleted. The message says why."""


# --- what the settings record for an environment ------------------------------------


def paths_of(platform: str) -> ModuleType:
    """Path handling for the platform a plan is made for, whatever machine makes it."""
    return ntpath if platform == "win32" else posixpath


def interpreter_in(tool: str, location: str, platform: str) -> str:
    """Where the interpreter of an environment is.

    A virtual environment (venv, uv) keeps it under `Scripts` on Windows and
    `bin` elsewhere. A conda prefix keeps it at the top on Windows. A pixi
    workspace keeps its default environment under `.pixi/envs/default`, which
    is laid out like a conda prefix.
    """
    path = paths_of(platform)
    if tool == "pixi":
        location = path.join(location, ".pixi", "envs", "default")
    if tool in ("venv", "uv"):
        if platform == "win32":
            return path.join(location, "Scripts", "python.exe")
        return path.join(location, "bin", "python")
    if platform == "win32":
        return path.join(location, "python.exe")
    return path.join(location, "bin", "python")


def entry_for(tool: str, location: str, platform: str) -> dict[str, str]:
    """The `backends.environments` value that makes the launcher run in this environment."""
    if tool in ("venv", "uv"):
        return {"venv": location}
    if tool == "pixi":
        return {"pixi": "default", "manifest": paths_of(platform).join(location, "pixi.toml")}
    return {"python": interpreter_in(tool, location, platform)}


# --- the registry file ----------------------------------------------------------------


def registry_path() -> Path:
    return settings.config_dir() / REGISTRY_FILE


def _load(path: Path) -> tuple[dict[str, Any], str | None]:
    """Every record in the file as it is written, and what is wrong with the file, if anything."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}, None
    except OSError as exc:
        return {}, f"could not be read ({type(exc).__name__})"
    try:
        data = json.loads(text)
    except ValueError:
        return {}, "is not valid JSON"
    except RecursionError:
        return {}, "is nested too deeply to read"
    if (
        not isinstance(data, dict)
        or data.get("version") != 1
        or not isinstance(data.get("envs"), dict)
    ):
        return {}, "is not in the expected shape"
    return data["envs"], None


def _valid(name: Any, record: Any) -> bool:
    if not isinstance(name, str) or not NAME.fullmatch(name) or not isinstance(record, dict):
        return False
    created = record.get("created")
    if isinstance(created, bool) or not isinstance(created, (int, float)):
        return False
    # JSON's NaN and Infinity read as floats, and `tt env list` cannot make a date of them.
    if isinstance(created, float) and not math.isfinite(created):
        return False
    if not all(isinstance(record.get(key), str) for key in ("tool", "path", "python", "torch")):
        return False
    if record["tool"] not in TOOLS or not os.path.isabs(record["path"]):
        return False
    return settings.validate_value("backends.environments.entry", record.get("entry"))[1] is None


def _warn_once(message: str) -> None:
    if message not in _WARNED:
        _WARNED.add(message)
        warn(message)


def unusable(path: Path | None = None) -> str | None:
    """A sentence saying that the registry file cannot be used, or None if it can."""
    problem = _load(path or registry_path())[1]
    return f"the list of environments ({REGISTRY_FILE}) {problem}" if problem else None


def read(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """The recorded environments by name. A file or record of the wrong shape is ignored."""
    records, problem = _load(path or registry_path())
    if problem:
        _warn_once(f"{REGISTRY_FILE} {problem}; the environments it lists are ignored")
    good = {name: record for name, record in records.items() if _valid(name, record)}
    if len(good) != len(records):
        _warn_once(f"{REGISTRY_FILE} has an entry that is not in the expected shape; ignored")
    return good


def _write(path: Path, records: dict[str, Any]) -> None:
    atomic_write_json(path, {"version": 1, "envs": records})


def add(name: str, record: dict[str, Any], path: Path | None = None) -> None:
    """Record one environment. Raises ValueError if the record or the file cannot be used.

    A file that cannot be read is never written over: it may hold records this
    version does not understand.
    """
    path = path or registry_path()
    if not _valid(name, record):
        raise ValueError("the environment's record is not in the expected shape")
    records, problem = _load(path)
    if problem:
        raise ValueError(f"{REGISTRY_FILE} {problem}; move it away and try again")
    _write(path, {**records, name: record})


def forget(name: str, path: Path | None = None) -> bool:
    """Take one environment off the list. False if it was not on it."""
    path = path or registry_path()
    records, problem = _load(path)
    if problem or name not in records:
        return False
    _write(path, {key: record for key, record in records.items() if key != name})
    return True


# --- the marker -----------------------------------------------------------------------


def marker_text(tool: str, name: str, created: float, created_files: tuple[str, ...] = ()) -> str:
    """The marker file of an environment.

    `created_files` is written for pixi only: the manifest and lock file, when
    the tracker created the manifest. They may be deleted with the environment;
    a manifest that was there before never is.
    """
    marker: dict[str, Any] = {
        "created_by": CREATED_BY,
        "tool": tool,
        "name": name,
        "created": created,
    }
    if created_files:
        marker["created_files"] = list(created_files)
    return json.dumps(marker, indent=2) + "\n"


def _lstat(path: Path | str) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except (OSError, ValueError):
        return None


def is_real_directory(path: Path | str) -> bool:
    """True for a directory that is not a symbolic link or a junction."""
    info = _lstat(path)
    return info is not None and not is_link(info) and stat.S_ISDIR(info.st_mode)


def _is_plain_file(path: Path | str) -> bool:
    info = _lstat(path)
    return info is not None and not is_link(info) and stat.S_ISREG(info.st_mode)


def read_marker(directory: Path | str) -> dict[str, Any] | None:
    """The marker in a directory, or None unless it is a plain file the tracker wrote."""
    path = Path(directory) / MARKER_FILE
    if not _is_plain_file(path):
        return None
    try:
        if path.stat().st_size > _MAX_MARKER_BYTES:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("created_by") != CREATED_BY:
        return None
    return data


# --- listing --------------------------------------------------------------------------


def _spec(value: Any, base: Path) -> envspec.EnvSpec | None:
    try:
        return envspec.from_config(value, base)
    except ValueError:
        return None


def _same_path(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return a is b
    return os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))


def _same(a: envspec.EnvSpec | None, b: envspec.EnvSpec | None) -> bool:
    """True if two settings entries run the same environment."""
    if a is None or b is None:
        return False
    return (
        a.kind == b.kind
        and a.name == b.name
        and _same_path(a.path, b.path)
        and _same_path(a.manifest, b.manifest)
    )


def same_environment(a: Any, b: Any) -> bool:
    """True if two `backends.environments` values run the same environment."""
    return _same(_spec(a, Path.cwd()), _spec(b, Path.cwd()))


def _manifest(spec: envspec.EnvSpec, effective: settings.Settings) -> str:
    """The manifest a pixi entry uses: its own, or the one of the project `tt` is run from."""
    return spec.manifest or str((effective.project_root or Path.cwd()) / "pixi.toml")


def _location(spec: envspec.EnvSpec, effective: settings.Settings) -> str:
    return _manifest(spec, effective) if spec.kind == "pixi" else str(spec.path)


def _exists(spec: envspec.EnvSpec, effective: settings.Settings) -> bool:
    """True if what the launcher would start is there: the interpreter, or the pixi manifest."""
    if spec.kind == "venv":
        return envspec.venv_python(str(spec.path)).is_file()
    if spec.kind == "python":
        return Path(str(spec.path)).is_file()
    return Path(_manifest(spec, effective)).is_file()


def _configured(effective: settings.Settings) -> dict[str, envspec.EnvSpec]:
    """`backends.environments` as launcher specs, without the entries that cannot be read."""
    entries = effective.get("backends.environments") or {}
    specs = {name: _spec(value, Path.cwd()) for name, value in entries.items()}
    return {name: spec for name, spec in specs.items() if spec is not None}


def list_environments(effective: settings.Settings | None = None) -> list[dict[str, Any]]:
    """Every environment the tracker created or the settings name.

    One created by the tracker is `managed`. One that is only in
    `backends.environments` was set up by hand: it is listed under the name of
    its backend, can be checked, and is never deleted.
    """
    effective = effective or settings.load()
    configured = _configured(effective)
    rows = []
    claimed: set[str] = set()
    for name, record in read().items():
        spec = _spec(record["entry"], Path.cwd())
        backends = [backend for backend, other in configured.items() if _same(spec, other)]
        claimed.update(backends)
        rows.append(
            {
                "name": name,
                "managed": True,
                "tool": record["tool"],
                "kind": spec.kind if spec else None,
                "location": record["path"],
                "exists": bool(spec) and _exists(spec, effective),
                # Not recorded for a pixi manifest that was there before: it decides.
                "python": record["python"] or None,
                "torch": record["torch"],
                "created": record["created"],
                "backends": backends,
            }
        )
    for backend, spec in configured.items():
        if backend in claimed:
            continue
        # Several backends may name the same environment: one row for all of them.
        backends = [b for b, other in configured.items() if b not in claimed and _same(spec, other)]
        claimed.update(backends)
        rows.append(
            {
                "name": backend,
                "managed": False,
                "tool": None,
                "kind": spec.kind,
                "location": _location(spec, effective),
                "exists": _exists(spec, effective),
                "python": None,
                "torch": None,
                "created": None,
                "backends": backends,
            }
        )
    return rows


# --- finding one by name --------------------------------------------------------------


@dataclass
class Found:
    """An environment found by name."""

    name: str  # the registry name when managed, else the backend key
    managed: bool
    entry: Any  # the `backends.environments` value that runs it
    record: dict[str, Any] | None = None  # the registry record, when managed


def find(name: str, effective: settings.Settings | None = None) -> Found | None:
    """An environment by registry name, or else by the backend it is configured for."""
    effective = effective or settings.load()
    records = read()
    if name in records:
        return Found(name, True, records[name]["entry"], records[name])
    entries = effective.get("backends.environments") or {}
    if name not in entries:
        return None
    spec = _spec(entries[name], Path.cwd())
    for managed, record in records.items():
        if _same(spec, _spec(record["entry"], Path.cwd())):
            return Found(managed, True, record["entry"], record)
    return Found(name, False, entries[name])


# --- removing -------------------------------------------------------------------------


@dataclass
class Removal:
    """What `remove` did."""

    name: str
    managed: bool
    forgotten: bool = False  # taken off the registry
    unset: list[str] = field(default_factory=list)  # settings removed, as "key (layer)"
    deleted: list[str] = field(default_factory=list)  # paths deleted
    left: list[str] = field(default_factory=list)  # paths kept, each with the reason
    missing: bool = False  # the directory to delete was already gone


def _make_writable(function: Callable[[str], Any], path: str, _error: Any) -> None:
    """Clear a read-only flag and try once more. Windows refuses to delete read-only files."""
    os.chmod(path, stat.S_IWRITE)
    function(path)


def _remove_tree(path: Path) -> None:
    """Delete a directory tree. Links and junctions inside it are removed, never followed."""
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_make_writable)
    else:
        shutil.rmtree(path, onerror=_make_writable)


def _remove_file(path: Path) -> None:
    """Delete one file or link."""
    try:
        os.unlink(path)
    except PermissionError:
        _make_writable(os.unlink, str(path), None)


def _remove_environment(directory: Path) -> None:
    """Delete an environment's directory, its marker last.

    Deleting can stop half way: Windows refuses to delete the files of a
    program that is still running. The marker is then still there, so the
    command can simply be run again.
    """
    for entry in sorted(os.listdir(directory)):
        path = directory / entry
        if entry == MARKER_FILE:
            continue
        if is_real_directory(path):
            _remove_tree(path)
        else:
            _remove_file(path)
    _remove_file(directory / MARKER_FILE)
    os.rmdir(directory)


def _delete_pixi(directory: Path, marker: dict[str, Any], removal: Removal) -> None:
    """Remove a pixi environment, and its manifest and lock file where they are the tracker's.

    The directory is the user's project, so it is never removed itself. The
    manifest and lock file go only if the tracker created the manifest and the
    directory holds nothing but what `pixi init` and the tracker put there.
    """
    environment = directory / ".pixi"
    if is_real_directory(environment):
        _remove_tree(environment)
        removal.deleted.append(str(environment))
    elif _lstat(environment) is not None:
        removal.left.append(f"{environment}: it is a link, not a directory")
    created = marker.get("created_files")
    created = created if isinstance(created, list) else []
    others = sorted(entry for entry in os.listdir(directory) if entry not in _PIXI_OWN)
    for name in _PIXI_MANIFESTS:
        path = directory / name
        if _lstat(path) is None:
            continue
        if name not in created:
            removal.left.append(f"{path}: it was there before the environment was created")
        elif others:
            removal.left.append(f"{path}: the directory also holds {', '.join(others[:5])}")
        elif _is_plain_file(path):
            _remove_file(path)
            removal.deleted.append(str(path))
        else:
            removal.left.append(f"{path}: it is not a plain file")
    _remove_file(directory / MARKER_FILE)
    removal.deleted.append(str(directory / MARKER_FILE))


def delete_directory(
    name: str, path: str | Path, removal: Removal | None = None, registry: Path | None = None
) -> Removal:
    """Delete the directory of an environment the tracker created. Raises Refused otherwise.

    All of these must hold: `path` is the path the registry records for `name`;
    it is a real directory, not a link or a junction, and neither is any
    directory above it; it holds the marker, and the marker names this
    environment and this tool. For pixi only the environment inside the
    directory is removed (see `_delete_pixi`).
    """
    removal = removal or Removal(name, True)
    record = read(registry).get(name)
    if record is None:
        raise Refused(f"no environment named {name} is recorded, so nothing is deleted")
    if not _same_path(str(path), record["path"]):
        raise Refused(f"{path} is not the path recorded for {name}, so it is not deleted")
    directory = Path(record["path"])
    if _lstat(directory) is None:
        removal.missing = True
        return removal
    if not is_real_directory(directory):
        raise Refused(f"{directory} is a link or a junction, not a directory; it is not deleted")
    # The recorded path was written with every link in it resolved. If it no
    # longer resolves to itself, a directory above it has since become a link.
    if not _same_path(os.path.realpath(directory), str(directory)):
        raise Refused(f"{directory} is now reached through a link or a junction; not deleted")
    marker = read_marker(directory)
    if marker is None:
        raise Refused(
            f"{directory} has no {MARKER_FILE} written by the tracker, so nothing shows that "
            "the tracker created it; it is not deleted"
        )
    if marker.get("name") != name or marker.get("tool") != record["tool"]:
        raise Refused(
            f"the {MARKER_FILE} in {directory} names another environment or tool; not deleted"
        )
    if record["tool"] == "pixi":
        _delete_pixi(directory, marker, removal)
    else:
        _remove_environment(directory)
        removal.deleted.append(str(directory))
    return removal


def _unset(entry: Any, effective: settings.Settings) -> list[str]:
    """Remove every `backends.environments` value that points at this environment."""
    target = _spec(entry, Path.cwd())
    done = []
    for layer in effective.layers:
        values = effective.by_layer.get(layer.name, {})
        entries = values.get("backends", {}).get("environments", {})
        for backend, value in entries.items():
            if _same(target, _spec(value, layer.path.parent)):
                key = f"backends.environments.{backend}"
                if settings.unset_value(layer.path, key):
                    done.append(f"{key} ({layer.name})")
    return done


def remove(name: str, delete: bool = False, effective: settings.Settings | None = None) -> Removal:
    """Forget an environment, and with `delete` remove the directory the tracker created.

    Raises LookupError if nothing has that name, and Refused, before anything
    is changed, if `delete` was asked for and the directory may not be deleted.
    """
    effective = effective or settings.load(refresh=True, quiet=True)
    found = find(name, effective)
    if found is None:
        raise LookupError(f"no environment or backend is called {name}")
    removal = Removal(found.name, found.managed)
    if delete:
        if not found.managed or found.record is None:
            raise Refused(
                f"{name} was set up by hand, not created by the tracker, so its directory is "
                "never deleted. Without --delete it is taken out of the settings only"
            )
        delete_directory(found.name, found.record["path"], removal)
    if found.managed:
        removal.forgotten = forget(found.name)
    removal.unset = _unset(found.entry, effective)
    return removal
