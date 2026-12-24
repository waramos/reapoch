"""Layered settings. Standard library only.

Settings come from several places, and a later one overrides an earlier one,
key by key:

    1. defaults      built in
    2. global        <config dir>/config.toml       one per user, outside any repository
    3. project       <project root>/tt.toml          committed with the project
    4. local         <project root>/tt.local.toml    never committed
    5. environment   TT_HOME, TT_STRICT_DEVICE
    6. explicit      command-line flags and arguments to `tt.init()`, applied by callers

Two rules keep this safe once a project is shared.

Machine settings stay off the record. Where the store is, which interpreters
provide each backend, where datasets live, how the store is cleaned up and in
which directories the dashboard may create environments describe one person's
machine. They are read only from the global file and from `tt.local.toml`,
which is gitignored.

A file that arrived with a project cannot point the tool at a program or a
directory. `tt.toml` may hold only portable settings; machine settings written
there are ignored. `tt.local.toml` is believed only when git does not track it
and the project directory has been approved on this machine (`tt config trust`,
or `tt config init --local`). A copy of that file inside a downloaded archive
is therefore inert.

Problems in a settings file never stop a training run. They become warnings.
"""

from __future__ import annotations

import copy
import math
import os
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import _tomledit
from ._util import (
    atomic_write_json,
    now,
    private_mkdir,
    read_json,
    read_text,
    run_git,
    safe_join,
    warn,
)

GLOBAL_FILE = "config.toml"
PROJECT_FILE = "tt.toml"
LOCAL_FILE = "tt.local.toml"
UI_FILE = "ui.json"
TRUST_FILE = "trusted.json"

SEQUENTIAL_MAPS = ("viridis", "magma", "inferno", "plasma", "cividis", "greys")
DIVERGING_MAPS = ("blue-orange", "blue-red", "purple-green")
# Colours for lines, bars and classes. Sources are acknowledged in
# THIRD_PARTY_NOTICES.md. Each list starts with colours that read on both a
# light and a dark background.
PALETTES: dict[str, tuple[str, ...]] = {
    "okabe-ito": (
        "#0072b2",
        "#e69f00",
        "#009e73",
        "#cc79a7",
        "#56b4e9",
        "#d55e00",
        "#f0e442",
        "#999999",
    ),
    "tableau": (
        "#4e79a7",
        "#f28e2b",
        "#e15759",
        "#76b7b2",
        "#59a14f",
        "#edc948",
        "#b07aa1",
        "#ff9da7",
        "#9c755f",
        "#bab0ac",
    ),
    "tol-bright": ("#4477aa", "#ee6677", "#228833", "#ccbb44", "#66ccee", "#aa3377", "#bbbbbb"),
    "tol-muted": (
        "#cc6677",
        "#332288",
        "#ddcc77",
        "#117733",
        "#88ccee",
        "#882255",
        "#44aa99",
        "#999933",
        "#aa4499",
    ),
    # One hue; the series differ in lightness only.
    "mono": ("#3d86bd", "#1f4f75", "#8dbde3", "#2a6592", "#62a3d6", "#b3d3ee"),
}
VIEWS = (
    "metrics",
    "system",
    "step_time",
    "analysis",
    "logs",
    "config",
    "provenance",
    "lineage",
    "files",
    "events",
    "queue",
    "models",
    "hardware",
    "environments",
)

# A colour is written into a style sheet, so nothing but six hex digits is accepted.
_COLOR = re.compile(r"#[0-9a-fA-F]{6}")
# A project name becomes a file name in the store when its appearance is registered.
PROJECT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,63}")
_MAX_TEXT = 1000
_MAX_FILE_BYTES = 1024 * 1024
_MAX_NAME = 100
_MAX_ITEMS = 64


# --- the schema -------------------------------------------------------------------


@dataclass(frozen=True)
class _Key:
    """One setting: its type, default and limits."""

    kind: str
    default: Any
    low: float | None = None
    high: float | None = None
    choices: tuple[str, ...] = ()
    machine: bool = False


def _flag(default: bool) -> _Key:
    return _Key("bool", default)


_SCHEMA: dict[str, Any] = {
    "project": _Key("str", ""),
    "store": _Key("path", None, machine=True),
    "backends": {
        "preference": _Key("strlist", []),
        "environments": _Key("environments", {}, machine=True),
    },
    "datasets": _Key("datasets", {}, machine=True),
    # Remote stores that `tt pull` copies runs from, by name: a URL each. A
    # machine setting: a project that arrived from elsewhere must not choose
    # which hosts this machine contacts.
    "remotes": _Key("remotes", {}, machine=True),
    # Workspace roots: the directories in which the dashboard may create
    # environments and projects. A machine setting: a project that arrived from
    # elsewhere must not be able to widen where a browser can write.
    "projects": {
        "roots": _Key("pathlist", [], machine=True),
    },
    "run": {
        "config": _Key("path", ""),
        "require_question": _flag(False),
        "require_prediction": _flag(False),
        "strict_device": _flag(False),
    },
    "capture": {
        "telemetry": _flag(True),
        "telemetry_interval": _Key("float", 2.0, 0.2, 3600),
        "step_timing": _flag(True),
        "timing_every": _Key("int", 50, 1, 1_000_000),
        "stdout": _flag(True),
        "git_patch": _flag(True),
        "dataset_fingerprint": _Key("enum", "stat", choices=("stat", "content")),
        "packages": _flag(True),
        "env_vars": _flag(True),
        "host_details": _flag(True),
    },
    "checkpoints": {
        "keep_last": _Key("int", 3, 0, 1_000_000),
        "best_metric": _Key("str", ""),
        "mode": _Key("enum", "min", choices=("min", "max")),
        "keep_every": _Key("int", 0, 0, 1_000_000),
        "keep_improved": _flag(False),
    },
    "analysis": {
        "max_batches": _Key("int", 4, 1, 10_000),
        "points": _Key("int", 21, 3, 201),
        "colormap": _Key("enum", "viridis", choices=SEQUENTIAL_MAPS),
    },
    # How the store is cleaned up. A machine setting: a project that arrived
    # from elsewhere must not be able to make `tt gc` delete more.
    "gc": {
        "older_than_days": _Key("float", 14.0, 0, 36_500, machine=True),
        "keep_last": _Key("int", 1, 0, 1_000_000, machine=True),
        "keep_best": _Key("bool", True, machine=True),
        "trash_days": _Key("float", 30.0, 0, 36_500, machine=True),
    },
    # Machine energy and location settings for `tt energy`. A committed `tt.toml`
    # must not set where the machine is or what electricity costs here.
    "energy": {
        "region": _Key("str", "", machine=True),
        "live": _Key("bool", False, machine=True),
        "other_watts": _Key("float-or-none", None, 0.0, 1_000_000.0, machine=True),
        "use": _Key("enum", "personal", choices=("personal", "enterprise"), machine=True),
        "mirror": _Key(
            "str",
            "https://raw.githubusercontent.com/waramos/reapoch-energy-data/main",
            machine=True,
        ),
        "price_source": _Key("str", "", machine=True),
        "price_adder_per_kwh": _Key("float-or-none", None, 0.0, 1_000_000.0, machine=True),
        "price_per_kwh": _Key("float-or-none", None, 0.0, 1_000_000.0, machine=True),
        "currency": _Key("str", "", machine=True),
        "country": _Key("str", "", machine=True),
        "g_co2e_per_kwh": _Key("float-or-none", None, 0.0, 10_000.0, machine=True),
    },
    "ui": {
        "theme": _Key("enum", "system", choices=("system", "light", "dark", "custom")),
        "accent": _Key("color-or-none", ""),
        "density": _Key("enum", "comfortable", choices=("comfortable", "compact")),
        "custom_theme": {
            "background": _Key("color", "#101418"),
            "panel": _Key("color", "#1a1e24"),
            "text": _Key("color", "#e4e8ee"),
            "muted": _Key("color", "#9aa5b3"),
            "border": _Key("color", "#303742"),
            "accent": _Key("color", "#6cb6ff"),
        },
        "colors": {
            "series": _Key("series", "okabe-ito"),
            "sequential": _Key("enum", "viridis", choices=SEQUENTIAL_MAPS),
            "diverging": _Key("enum", "blue-orange", choices=DIVERGING_MAPS),
        },
        "views": {name: _flag(True) for name in VIEWS},
        "charts": {
            "max_points": _Key("int", 2000, 100, 20_000),
            "live": _flag(True),
            "smoothing": _Key("float", 0.0, 0.0, 0.98),
            "height": _Key("int", 220, 120, 600),
        },
    },
}

# What a warning calls each layer. Never a path: warnings are shown in the dashboard.
_LABELS = {
    "global": f"{GLOBAL_FILE} (global)",
    "project": PROJECT_FILE,
    "local": LOCAL_FILE,
    "ui": "dashboard preferences",
}


def _defaults(schema: dict[str, Any] | None = None) -> dict[str, Any]:
    schema = _SCHEMA if schema is None else schema
    return {
        name: _defaults(spec) if isinstance(spec, dict) else copy.deepcopy(spec.default)
        for name, spec in schema.items()
    }


def _spec(key: str) -> _Key | dict[str, Any] | None:
    node: Any = _SCHEMA
    for part in key.split("."):
        if isinstance(node, _Key):
            # `datasets.mnist` and `backends.environments.rocm` are entries of a table setting.
            return node if node.kind in ("datasets", "environments", "remotes") else None
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def keys() -> list[str]:
    """Every setting, as a dotted key, in the order of the schema."""

    def walk(schema: dict[str, Any], prefix: str) -> list[str]:
        out = []
        for name, spec in schema.items():
            out += walk(spec, f"{prefix}{name}.") if isinstance(spec, dict) else [prefix + name]
        return out

    return walk(_SCHEMA, "")


def is_machine_key(key: str) -> bool:
    """True for a setting that describes this machine and is never read from `tt.toml`."""
    spec = _spec(key)
    if isinstance(spec, _Key):
        return spec.machine
    if isinstance(spec, dict):
        return bool(spec) and all(is_machine_key(f"{key}.{name}") for name in spec)
    return False


# --- validation -------------------------------------------------------------------


class _Report:
    def __init__(
        self,
        layer: str,
        base: Path | None,
        portable_only: bool,
        tracked: bool,
        misnamed: bool = False,
        unchecked: bool = False,
    ) -> None:
        self.label = _LABELS.get(layer, layer)
        self.base = base
        self.portable_only = portable_only
        self.tracked = tracked
        self.misnamed = misnamed
        self.unchecked = unchecked
        self.problems: list[str] = []

    def add(self, message: str) -> None:
        self.problems.append(f"{self.label}: {message}")


def _path(value: Any, base: Path | None) -> str | None:
    """A path setting as text: `~` expanded, and made absolute when the file's directory is known.

    Environment variables are not expanded.
    """
    if not isinstance(value, str) or not value or "\x00" in value or len(value) > _MAX_TEXT:
        return None
    try:
        path = Path(value).expanduser()  # `~name` for a user that does not exist raises
        if base is not None and not path.is_absolute():
            path = base / path
        return str(path)
    except (OSError, RuntimeError, ValueError):
        return None


def _range(spec: _Key) -> str:
    """The range a number must be in, naming only the bounds the setting has."""
    if spec.high is None:
        return f"must be at least {spec.low:g}"
    if spec.low is None:
        return f"must be at most {spec.high:g}"
    return f"must be between {spec.low:g} and {spec.high:g}"


def _number(value: Any, spec: _Key, whole: bool) -> tuple[Any, str | None]:
    if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)):
        return None, "must be a whole number" if whole else "must be a number"
    if isinstance(value, float) and not math.isfinite(value):
        return None, "must be a finite number"
    # Compared before it becomes a float: an integer too large for one, such as 1
    # followed by 400 zeros, is then refused for its range like any other.
    if (spec.low is not None and value < spec.low) or (spec.high is not None and value > spec.high):
        return None, _range(spec)
    if not whole:
        try:
            value = float(value)
        except OverflowError:  # too large for a float, and no bound on that side
            return None, "must be a finite number"
    return value, None


def _remote(value: Any) -> tuple[str | None, str | None]:
    """A remote store's URL, checked the way `tt pull` will read it."""
    from .remote.transport import parse_url

    try:
        parse_url(value)
    except ValueError as exc:
        return None, f"must be a remote URL: {exc}"
    return value.strip(), None


def _environment(value: Any, base: Path | None) -> tuple[Any, str | None]:
    """One `[backends.environments]` entry: a pixi environment name, or a small table."""
    shapes = (
        "must be a pixi environment name, { venv = PATH }, { python = PATH } "
        "or { pixi = NAME, manifest = PATH }"
    )
    if isinstance(value, str):
        return (value, None) if value and len(value) <= _MAX_NAME else (None, shapes)
    if not isinstance(value, dict):
        return None, shapes
    names = set(value)
    if names in ({"venv"}, {"python"}):
        (kind,) = names
        path = _path(value[kind], base)
        return ({kind: path}, None) if path else (None, shapes)
    if names in ({"pixi"}, {"pixi", "manifest"}):
        name = value["pixi"]
        if not isinstance(name, str) or not name or len(name) > _MAX_NAME:
            return None, shapes
        out = {"pixi": name}
        if "manifest" in value:
            manifest = _path(value["manifest"], base)
            if not manifest:
                return None, shapes
            out["manifest"] = manifest
        return out, None
    return None, shapes


def _check(spec: _Key, value: Any, key: str, report: _Report) -> tuple[Any, str | None]:
    """The cleaned value, or the reason it is not acceptable."""
    kind = spec.kind
    if kind == "bool":
        return (value, None) if isinstance(value, bool) else (None, "must be true or false")
    if kind == "int":
        return _number(value, spec, whole=True)
    if kind == "float":
        return _number(value, spec, whole=False)
    if kind == "float-or-none":
        if value is None:
            return None, None
        return _number(value, spec, whole=False)
    if kind == "str":
        if isinstance(value, str) and len(value) <= _MAX_TEXT and "\x00" not in value:
            return value, None
        return None, "must be text"
    if kind == "enum":
        if isinstance(value, str) and value in spec.choices:
            return value, None
        return None, "must be one of " + ", ".join(spec.choices)
    if kind == "strlist":
        if (
            isinstance(value, list)
            and len(value) <= _MAX_ITEMS
            and all(isinstance(item, str) and 0 < len(item) <= _MAX_NAME for item in value)
        ):
            return list(value), None
        return None, "must be a list of names"
    if kind in ("color", "color-or-none"):
        if kind == "color-or-none" and value == "":
            return "", None
        if isinstance(value, str) and _COLOR.fullmatch(value):
            return value.lower(), None
        return None, "must be a colour written as # and six hex digits, such as #3b82f6"
    if kind == "series":
        if isinstance(value, str) and value in PALETTES:
            return value, None
        if (
            isinstance(value, list)
            and 2 <= len(value) <= 12
            and all(isinstance(item, str) and _COLOR.fullmatch(item) for item in value)
        ):
            return [item.lower() for item in value], None
        return None, (
            "must be a palette name ("
            + ", ".join(PALETTES)
            + ") or a list of 2 to 12 colours such as #3b82f6"
        )
    if kind == "path":
        if value == "" and spec.default == "":
            return "", None
        path = _path(value, report.base)
        return (path, None) if path else (None, "must be a path")
    if kind == "pathlist":
        problem = "must be a list of directories"
        if not isinstance(value, list) or len(value) > _MAX_ITEMS:
            return None, problem
        paths = [_path(item, report.base) for item in value]
        return (paths, None) if all(paths) else (None, problem)
    if kind in ("datasets", "environments", "remotes"):
        if not isinstance(value, dict):
            return None, "must be a table"
        out = {}
        for name, entry in value.items():
            if not isinstance(name, str) or not name or len(name) > _MAX_NAME:
                report.add(f"'{key}' has an entry with an unusable name; ignored")
                continue
            if kind == "datasets":
                cleaned = _path(entry, report.base)
                problem = None if cleaned else "must be a path"
            elif kind == "remotes":
                cleaned, problem = _remote(entry)
            else:
                cleaned, problem = _environment(entry, report.base)
            if problem:
                report.add(f"'{key}.{name}' {problem}; ignored")
            else:
                out[name] = cleaned
        return out, None
    raise AssertionError(f"unknown kind {kind}")


def _machine_message(key: str, report: _Report) -> str:
    if report.misnamed:
        return (
            f"'{key}' is ignored because the file on disk is not named exactly {LOCAL_FILE} "
            "(its letter case differs), so whether git tracks it cannot be checked. Rename it"
        )
    if report.tracked:
        return (
            f"'{key}' is ignored because {LOCAL_FILE} is committed to git. That file describes "
            f"one machine: take it out of version control (git rm --cached {LOCAL_FILE}) and "
            "list it in .gitignore"
        )
    if report.unchecked:
        return (
            f"'{key}' is ignored because {LOCAL_FILE} is inside a git repository and git "
            "could not be asked whether the file is committed. Install git or repair the "
            "repository, or put the setting in your own settings with 'tt config set'"
        )
    if report.label == LOCAL_FILE:
        return (
            f"'{key}' is ignored because this project directory has not been approved on this "
            f"machine. If you wrote {LOCAL_FILE} yourself, run 'tt config trust' in the project"
        )
    return (
        f"'{key}' describes one machine and is ignored here; put it in {LOCAL_FILE}, "
        "which is not committed"
    )


def _validate_table(
    data: dict[str, Any], schema: dict[str, Any], prefix: str, report: _Report
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, value in data.items():
        key = f"{prefix}{name}"
        spec = schema.get(name) if isinstance(name, str) else None
        if spec is None:
            report.add(f"unknown setting '{key}' is ignored")
        elif isinstance(spec, dict):
            if not isinstance(value, dict):
                report.add(f"'{key}' must be a table; ignored")
                continue
            inner = _validate_table(value, spec, f"{key}.", report)
            if inner:
                out[name] = inner
        elif spec.machine and report.portable_only:
            report.add(_machine_message(key, report))
        else:
            cleaned, problem = _check(spec, value, key, report)
            if problem:
                report.add(f"'{key}' {problem}; ignored")
            else:
                out[name] = cleaned
    return out


def validate(
    data: dict[str, Any],
    layer: str,
    base: Path | None = None,
    tracked: bool = False,
    trusted: bool = True,
    misnamed: bool = False,
    unchecked: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Check the contents of one settings file.

    Returns the settings that are acceptable and a warning for each one that is
    not. `layer` is `global`, `project` or `local`. Machine settings are
    dropped from the project layer, and from the local layer when git tracks
    the file (`tracked`), the project has not been approved (`trusted` is
    false) or the file's name differs from `tt.local.toml` by letter case
    (`misnamed`), or the file is in a repository and git could not be asked
    whether it tracks it (`unchecked`). With `base`, the directory holding the
    file, relative paths are made absolute.
    """
    local = layer == "local"
    portable_only = layer == "project" or (
        local and (tracked or misnamed or unchecked or not trusted)
    )
    report = _Report(
        layer,
        base,
        portable_only,
        tracked=local and tracked,
        misnamed=local and misnamed,
        unchecked=local and unchecked,
    )
    if not isinstance(data, dict):
        return {}, [f"{report.label}: must hold a table of settings"]
    clean = _validate_table(data, _SCHEMA, "", report)
    return clean, report.problems


def validate_ui(data: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Check a whole or partial `[ui]` table. Returns what is acceptable, and the problems."""
    report = _Report("ui", None, portable_only=True, tracked=False)
    if not isinstance(data, dict):
        return {}, [f"{report.label}: must hold a table of settings"]
    return _validate_table(data, _SCHEMA["ui"], "ui.", report), report.problems


def validate_value(key: str, value: Any) -> tuple[Any, str | None]:
    """Check one setting given by its dotted key. Returns the cleaned value, or the problem."""
    spec = _spec(key)
    if not isinstance(spec, _Key):
        return None, f"unknown setting '{key}'"
    depth = len(key.split("."))
    table_depth = {"datasets": 1, "environments": 2, "remotes": 1}.get(spec.kind)
    if table_depth is not None and depth > table_depth + 1:
        return None, f"unknown setting '{key}'"
    if table_depth is not None and depth == table_depth + 1:
        # One entry of a table setting: `datasets.mnist`, `backends.environments.rocm`.
        if spec.kind == "datasets":
            cleaned = _path(value, None)
            problem = None if cleaned else "must be a path"
        elif spec.kind == "remotes":
            cleaned, problem = _remote(value)
        else:
            cleaned, problem = _environment(value, None)
    else:
        if spec.kind == "float-or-none" and value is None:
            return None, f"'{key}' must be a number"
        report = _Report("global", None, portable_only=False, tracked=False)
        cleaned, problem = _check(spec, value, key, report)
        if problem is None and report.problems:
            return None, "; ".join(report.problems)
    return (cleaned, None) if problem is None else (None, f"'{key}' {problem}")


# --- where the files are ------------------------------------------------------------


def config_dir() -> Path:
    """The per-user directory for `config.toml`, outside every repository.

    `TT_CONFIG_DIR` if set. Otherwise `%APPDATA%\\training-tracker` on Windows,
    `~/Library/Application Support/training-tracker` on macOS, and
    `$XDG_CONFIG_HOME/training-tracker` or `~/.config/training-tracker` elsewhere.
    """
    override = os.environ.get("TT_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        roaming = os.environ.get("APPDATA")
        base = Path(roaming) if roaming else Path.home() / "AppData" / "Roaming"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "training-tracker"


def global_config_path() -> Path:
    return config_dir() / GLOBAL_FILE


def ui_overrides_path() -> Path:
    return config_dir() / UI_FILE


def trust_path() -> Path:
    return config_dir() / TRUST_FILE


def _exists(path: Path) -> bool:
    """True if something is at `path`. A directory that may not be read counts as empty.

    Looking for settings climbs through parent directories, and on a shared
    machine or inside a sandbox some of them are closed to this user. That
    must not stop a training run.
    """
    try:
        os.stat(path)
    except (OSError, ValueError):
        return False
    return True


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except (OSError, ValueError):
        return False


def _has_settings(directory: Path) -> bool:
    return _is_file(directory / PROJECT_FILE) or _is_file(directory / LOCAL_FILE)


def find_project_root(cwd: Path | None = None) -> Path | None:
    """The directory whose `tt.toml` or `tt.local.toml` applies to `cwd`, if any.

    `TT_PROJECT_DIR` names it outright; set to an empty value, it turns project
    settings off. Otherwise the search starts at `cwd` and climbs to the root
    of the git repository and no further, so that a file left in a shared
    parent directory cannot configure the tool. Outside a repository only `cwd`
    itself is looked at.
    """
    if "TT_PROJECT_DIR" in os.environ:
        # Named outright: it is the project directory whether or not it holds a file yet.
        value = os.environ["TT_PROJECT_DIR"]
        return Path(value).expanduser().absolute() if value else None
    for directory in _search_chain(cwd):
        if _has_settings(directory):
            return directory
    return None


def _search_chain(cwd: Path | None = None) -> list[Path]:
    """The directories whose settings files may apply to `cwd`, nearest first."""
    if "TT_PROJECT_DIR" in os.environ:
        value = os.environ["TT_PROJECT_DIR"]
        return [Path(value).expanduser().absolute()] if value else []
    start = Path(cwd).absolute() if cwd is not None else Path.cwd()
    chain = []
    for directory in (start, *start.parents):
        chain.append(directory)
        if _exists(directory / ".git"):
            return chain
    return [start]


def find_project_file(cwd: Path | None = None) -> Path | None:
    """The `tt.toml` that applies to `cwd`: the nearest one, inside the same repository.

    Looked for on its own, as the local file is: a sub-directory that holds only a
    `tt.local.toml` still gets the `tt.toml` above it.
    """
    for directory in _search_chain(cwd):
        if _is_file(directory / PROJECT_FILE):
            return directory / PROJECT_FILE
    return None


def find_local_file(cwd: Path | None = None) -> Path | None:
    """The `tt.local.toml` that applies to `cwd`: the nearest one, inside the same repository.

    It need not sit beside the `tt.toml` that applies. A repository can hold
    several projects, each with its own committed `tt.toml`, and one local
    file at its root that says where this machine keeps runs and datasets.
    """
    for directory in _search_chain(cwd):
        if _is_file(directory / LOCAL_FILE):
            return directory / LOCAL_FILE
    return None


# --- approving a project's local file -------------------------------------------------


def _trust_key(root: Path) -> str:
    try:
        resolved = Path(root).resolve()
    except (OSError, RuntimeError):
        resolved = Path(root).absolute()
    return os.path.normcase(str(resolved))


def _trusted_roots() -> list[str]:
    data = read_json(trust_path(), {})
    roots = data.get("projects") if isinstance(data, dict) else None
    return [root for root in roots if isinstance(root, str)] if isinstance(roots, list) else []


def is_trusted(root: Path) -> bool:
    """True if `tt.local.toml` in this project directory may set machine settings."""
    return _trust_key(root) in _trusted_roots()


def trust_project(root: Path) -> bool:
    """Approve a project directory on this machine. False if it already was."""
    key = _trust_key(root)
    roots = _trusted_roots()
    if key in roots:
        return False
    atomic_write_json(trust_path(), {"version": 1, "projects": sorted([*roots, key])})
    _forget()
    return True


def untrust_project(root: Path) -> bool:
    """Withdraw the approval of a project directory. False if it was not approved."""
    key = _trust_key(root)
    roots = _trusted_roots()
    if key not in roots:
        return False
    atomic_write_json(trust_path(), {"version": 1, "projects": [r for r in roots if r != key]})
    _forget()
    return True


_TRACKED: dict[str, bool | None] = {}

# What git says when no directory from here upward holds a repository.
_NO_REPOSITORY = "not a git repository (or any"

# Where a disk takes `Project` and `project` for one directory, git is asked the same way.
_CASE_BLIND = sys.platform in ("win32", "darwin")


def _git_state(path: Path) -> bool | None:
    """Whether git tracks this file: True, False, or None when that cannot be known.

    Outside a repository nothing tracks it. Inside one, git is asked; None is the answer
    when git is missing, does not finish, or fails for a reason other than the file not
    being tracked (a repository it will not open, a damaged index).
    """
    key = str(path)
    if key in _TRACKED:
        return _TRACKED[key]
    tracked: bool | None = False
    # The directory the file is really in: a project reached through a link has the
    # repository of the place the link leads to, and none of the link's own parents.
    directory = Path(os.path.realpath(path.parent))
    path = directory / path.name
    above = {directory, *directory.parents, *Path(key).parent.parents}
    if any(_exists(parent / ".git") for parent in above):
        # This directory is not trusted yet, and a repository's own
        # configuration can name programs for git to run: `run_git` starts none.
        # The directory of a project that is about to be made is not there yet, and no
        # program starts in a directory that is missing: git is asked from the nearest one
        # that is there, about the path from it, taken letter for letter. On a disk that
        # does not tell letter case apart, a committed `Project/tt.local.toml` is the file
        # a new `project` would hold, so there the case is not held against the match.
        start = next((p for p in (directory, *directory.parents) if p.is_dir()), directory)
        how = ":(literal,icase)" if _CASE_BLIND else ":(literal)"
        name = how + path.relative_to(start).as_posix()
        result = run_git(["ls-files", "--error-unmatch", "--", name], start, timeout=15)
        if result is None:
            tracked = None
        elif result.returncode == 0:
            tracked = True
        elif result.returncode == 1 or _NO_REPOSITORY in (result.stderr or ""):
            # Git looked in this directory and every one above and found no repository:
            # a `.git` it does not take for one commits nothing. A repository it names
            # and cannot open (a worktree whose main directory is away) is another matter,
            # and falls to the answer below: not known.
            tracked = False
        else:
            tracked = None
    _TRACKED[key] = tracked
    return tracked


def _git_tracks(path: Path) -> bool:
    """True if git is known to track this file."""
    return _git_state(path) is True


def git_unchecked(path: Path) -> bool:
    """True if the file is inside a repository and git could not say whether it tracks it.

    Such a file may be a committed one, so it is given no more than a tracked file is.
    """
    return _git_state(path) is None


# --- loading --------------------------------------------------------------------------


@dataclass(frozen=True)
class Layer:
    """One settings file: which layer it is, where it is, and whether it is believed."""

    name: str
    path: Path
    exists: bool
    tracked: bool = False
    trusted: bool = True


@dataclass
class Settings:
    """The settings in effect, and where each came from."""

    values: dict[str, Any]
    sources: dict[str, str]
    layers: list[Layer]
    project_root: Path | None
    warnings: list[str] = field(default_factory=list)
    by_layer: dict[str, dict[str, Any]] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        """One setting by dotted key, such as `capture.telemetry`."""
        node: Any = self.values
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return copy.deepcopy(node)

    def section(self, name: str) -> dict[str, Any]:
        """A copy of one table, such as `capture` or `ui.colors`."""
        value = self.get(name)
        return value if isinstance(value, dict) else {}

    def store(self) -> Path:
        """Where runs are kept: `TT_HOME`, then the `store` setting, then `~/.training-tracker`."""
        override = os.environ.get("TT_HOME")
        if override:
            return Path(override).expanduser()
        value = self.values.get("store")
        return Path(value) if value else Path.home() / ".training-tracker"

    def store_source(self) -> str:
        """Which layer decided `store()`."""
        if os.environ.get("TT_HOME"):
            return "environment"
        return self.sources.get("store", "default")

    def layer_names(self) -> list[str]:
        """The file layers that contributed at least one setting."""
        return [layer.name for layer in self.layers if self.by_layer.get(layer.name)]


def _default_sources() -> dict[str, str]:
    return {key: "default" for key in keys() if not isinstance(_spec(key).default, dict)}


def _merge(
    target: dict[str, Any],
    sources: dict[str, str],
    values: dict[str, Any],
    layer: str,
    schema: dict[str, Any],
    prefix: str,
) -> None:
    """Lay one file's settings over what is there. Tables merge; everything else replaces."""
    for name, value in values.items():
        spec = schema[name]
        key = f"{prefix}{name}"
        if isinstance(spec, dict):
            _merge(target.setdefault(name, {}), sources, value, layer, spec, f"{key}.")
        elif spec.kind in ("datasets", "environments", "remotes"):
            target[name] = {**(target.get(name) or {}), **copy.deepcopy(value)}
            for entry in value:
                sources[f"{key}.{entry}"] = layer
        else:
            target[name] = copy.deepcopy(value)
            sources[key] = layer


def _read_toml(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        if path.stat().st_size > _MAX_FILE_BYTES:
            return None, "it is far larger than a settings file should be"
        # utf-8-sig: editors on Windows often write a byte-order mark, which
        # the TOML parser rejects.
        return tomllib.loads(read_text(path, "utf-8-sig")), None
    except tomllib.TOMLDecodeError as exc:
        return None, f"it is not valid TOML ({exc})"
    except RecursionError:
        return None, "it is nested too deeply to read"
    except Exception as exc:  # noqa: BLE001 - a settings file must never stop a run
        return None, f"it could not be read ({type(exc).__name__})"


def _truthy(text: str) -> bool:
    return text.strip().lower() in ("1", "true", "yes", "on")


def _inside(path: str, root: Path) -> bool:
    try:
        return Path(path).resolve().is_relative_to(root.resolve())
    except (OSError, RuntimeError, ValueError):
        return False


def _named_exactly(path: Path) -> bool:
    """True if the directory really holds a file with this exact name, letter case included."""
    try:
        return path.name in os.listdir(path.parent)
    except OSError:
        return False


def _keep_switches_off(
    clean: dict[str, Any], values: dict[str, Any], layer: str, warnings: list[str]
) -> None:
    """Stop a file that came with a project from recording more than its user allows.

    The `[capture]` switches decide what a run writes about the machine and
    its user. Someone who turned one off in their own settings must not have
    it turned back on by a `tt.toml` they cloned. Such a file may still turn
    a switch off.
    """
    capture = clean.get("capture")
    if not isinstance(capture, dict):
        return
    for key in [k for k, v in capture.items() if v is True and values["capture"].get(k) is False]:
        del capture[key]
        warnings.append(
            f"{_LABELS[layer]}: 'capture.{key}' is turned off in your own settings and is "
            "not turned back on by a project's file; ignored"
        )


def _build(root: Path | None, files: list[tuple[str, Path]]) -> Settings:
    values = _defaults()
    sources = _default_sources()
    settings = Settings(values, sources, [], root)
    for name, path in files:
        exists = _is_file(path)
        tracked = name == "local" and exists and _git_tracks(path)
        # Approval belongs to the directory that holds the local file.
        trusted = name != "local" or is_trusted(path.parent)
        # Where letter case does not matter to the file system, `TT.LOCAL.TOML`
        # is read as the local file while git knows it under another name.
        misnamed = name == "local" and exists and not _named_exactly(path)
        unchecked = name == "local" and exists and git_unchecked(path)
        settings.layers.append(Layer(name, path, exists, tracked, trusted))
        if not exists:
            continue
        data, problem = _read_toml(path)
        if data is None:
            settings.warnings.append(f"{_LABELS[name]} is ignored: {problem}")
            continue
        clean, problems = validate(
            data,
            name,
            base=path.parent,
            tracked=tracked,
            trusted=trusted,
            misnamed=misnamed,
            unchecked=unchecked,
        )
        settings.warnings += problems
        if name == "project" or (
            name == "local" and (tracked or misnamed or unchecked or not trusted)
        ):
            _keep_switches_off(clean, values, name, settings.warnings)
        settings.by_layer[name] = clean
        _merge(values, sources, clean, name, _SCHEMA, "")

    default_config = values["run"]["config"]
    bounds = [root] if root is not None else []
    project_file = dict(files).get("project")
    if root is not None and project_file is not None and sources.get("run.config") == "project":
        # A `tt.toml` above a directory that holds only a local file: what it names lies in
        # its own directory, which is in the same repository.
        bounds.append(Path(project_file).parent)
    if default_config and not (
        any(_inside(default_config, bound) for bound in bounds) and _is_file(Path(default_config))
    ):
        settings.warnings.append(
            "'run.config' must name a file inside the project directory; ignored"
        )
        values["run"]["config"] = ""
        sources["run.config"] = "default"

    strict = os.environ.get("TT_STRICT_DEVICE")
    if strict is not None and strict != "":
        values["run"]["strict_device"] = _truthy(strict)
        sources["run.strict_device"] = "environment"
    return settings


def _signature(path: Path) -> tuple[int, int] | None:
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_mtime_ns, info.st_size


_CACHE: tuple[Any, Settings] | None = None
_EMITTED: set[str] = set()


def _forget() -> None:
    global _CACHE
    _CACHE = None


def load(cwd: Path | None = None, refresh: bool = False, quiet: bool = False) -> Settings:
    """The settings in effect for a working directory (the current one by default).

    The result is kept for the process and reused until a settings file, the
    working directory or a relevant environment variable changes; `refresh`
    rereads everything. Each warning is printed once per process, unless
    `quiet`; all of them are in `.warnings` either way.
    """
    global _CACHE
    where = Path(cwd).absolute() if cwd is not None else Path.cwd()
    if refresh:
        _TRACKED.clear()
        _forget()
    root = find_project_root(where)
    files = [("global", global_config_path())]
    if root is not None:
        # Each file is looked for on its own: either may sit above the other.
        files += [
            ("project", find_project_file(where) or root / PROJECT_FILE),
            ("local", find_local_file(where) or root / LOCAL_FILE),
        ]
    key = (
        str(where),
        str(root),
        os.environ.get("TT_STRICT_DEVICE"),
        tuple((name, str(path), _signature(path)) for name, path in files),
        _signature(trust_path()),
    )
    if _CACHE is None or _CACHE[0] != key:
        try:
            built = _build(root, files)
        except Exception as exc:  # noqa: BLE001 - settings must never stop a training run
            built = Settings(_defaults(), _default_sources(), [], root)
            built.warnings.append(
                f"the settings could not be read ({type(exc).__name__}); defaults are in use"
            )
        _CACHE = (key, built)
    settings = _CACHE[1]
    if not quiet:
        for message in settings.warnings:
            if message not in _EMITTED:
                _EMITTED.add(message)
                warn(message)
    return settings


# --- editing files ----------------------------------------------------------------------


def set_value(path: Path, key: str, value: Any) -> None:
    """Set one key in a settings file, keeping its comments and every other line.

    The file and the key's table are created if needed. Raises ValueError and
    writes nothing if the change cannot be made safely.
    """
    _tomledit.set_value(path, key, value)
    _forget()


def unset_value(path: Path, key: str) -> bool:
    """Remove one key from a settings file. False if the file or the key is not there."""
    removed = _tomledit.unset_value(path, key)
    _forget()
    return removed


_GLOBAL_TEMPLATE = """\
# Reapoch: settings for this user on this machine.
# This file lives outside every repository, so nothing in it is ever committed.
# Every line is optional. Remove the leading "# " from a line to use it.
# To see the settings in effect and where each one comes from:  tt config show --origin

# Where runs are stored. Default: ~/.training-tracker
# store = "D:/ml-runs"

# Which backend a script gets when it asks for "auto", first match first.
# [backends]
# preference = ["rocm", "directml", "cpu"]

# The environment that provides each backend. One of:
#   { venv = "a virtual environment directory" }
#   { python = "an interpreter" }
#   { pixi = "an environment name", manifest = "a pixi.toml" }
# [backends.environments]
# rocm = { venv = "D:/venvs/rocm" }
# cpu = { python = "/usr/bin/python3" }

# Short names for dataset directories: run.dataset("mnist")
# [datasets]
# mnist = "D:/data/mnist"

# Directories in which the dashboard may create environments and projects,
# when it was started with "tt serve --allow-actions". Without any, it can
# create environments only inside the store.
# [projects]
# roots = ["D:/ml"]

# What a run records. Turning things off makes runs lighter and more private.
# [capture]
# telemetry = true           # sample CPU and GPU use
# telemetry_interval = 2.0   # seconds between samples
# step_timing = true         # time spent loading data, transferring, computing
# timing_every = 50          # time every Nth step
# stdout = true              # keep the script's output as stdout.log and stderr.log
# git_patch = true           # save uncommitted changes as a patch
# dataset_fingerprint = "stat"  # content reads every file; both methods cache for a day
# packages = true            # list the installed packages
# env_vars = true            # record a short allow-list of environment variables
# host_details = true        # record user name, host name and local paths (never exported)

# [checkpoints]
# keep_last = 3              # 0 keeps every checkpoint
# best_metric = "val/loss"
# mode = "min"
# keep_every = 0             # also keep every Nth checkpoint saved
# keep_improved = false      # also keep each checkpoint that was the best so far

# Defaults for "tt gc", which frees disk space.
# [gc]
# older_than_days = 14.0     # leave runs that ended more recently than this alone
# keep_last = 1              # newest kept per run; 0 keeps none for being new
# keep_best = true           # also keep the best checkpoint
# trash_days = 30.0          # delete removed runs for good after this long

# How the dashboard looks. The dashboard's Settings page changes these too.
# [ui]
# theme = "system"           # system, light, dark or custom
# density = "comfortable"    # comfortable or compact
# [ui.colors]
# series = "okabe-ito"       # okabe-ito, tableau, tol-bright, tol-muted, mono, or a list
# sequential = "viridis"     # viridis, magma, inferno, plasma, cividis, greys
# diverging = "blue-orange"  # blue-orange, blue-red, purple-green
"""

_PROJECT_TEMPLATE = """\
# Reapoch: settings for this project. This file is meant to be committed.
#
# It holds portable settings only. Where runs are stored, which interpreters to
# use and where datasets are describe one machine: put those in tt.local.toml,
# which is never committed. They are ignored if written here.
# Every line is optional. Remove the leading "# " from a line to use it.

# The project name given to runs started in this directory.
# project = "my-project"

# [run]
# config = "configs/default.toml"   # default hyperparameters, a file in this project
# require_question = false          # refuse to start a run without --question
# require_prediction = false        # refuse to start a run without --predict
# strict_device = false             # fail instead of falling back to another backend

# What a run records. Turning things off makes runs lighter and more private.
# [capture]
# telemetry = true
# step_timing = true
# git_patch = true
# dataset_fingerprint = "stat"

# [checkpoints]
# keep_last = 3              # 0 keeps every checkpoint during training
# best_metric = "val/loss"
# mode = "min"
# keep_every = 0             # also keep every Nth checkpoint saved, e.g. 10
# keep_improved = false      # also keep each checkpoint that was the best so far

# [analysis]
# max_batches = 4
# colormap = "viridis"

# How this project looks in the dashboard, which helps tell projects apart.
# [ui]
# accent = "#3b82f6"
# [ui.colors]
# series = "okabe-ito"
# sequential = "viridis"
# [ui.views]
# system = true
# lineage = true
"""

_LOCAL_TEMPLATE = """\
# DO NOT COMMIT THIS FILE. Keep tt.local.toml in .gitignore.
#
# Reapoch: settings for this project on this machine. They say where
# runs are stored, which interpreters to use and where datasets are, which is
# nobody else's business and of no use on another machine.
#
# The machine settings below are ignored if git tracks this file, and until the
# project directory has been approved on this machine with:  tt config trust
# Every line is optional. Remove the leading "# " from a line to use it.

# Where this project's runs are stored. A relative path starts at this file.
# store = "D:/ml-runs"

# [backends.environments]
# rocm = { venv = "D:/venvs/rocm" }
# cpu = { python = "/usr/bin/python3" }

# [datasets]
# mnist = "D:/data/mnist"

# Anything from tt.toml can be overridden here for this machine as well.
# [capture]
# telemetry = false
"""

_TEMPLATES = {"global": _GLOBAL_TEMPLATE, "project": _PROJECT_TEMPLATE, "local": _LOCAL_TEMPLATE}


def template(kind: str) -> str:
    """A commented starter file for the `global`, `project` or `local` layer."""
    if kind not in _TEMPLATES:
        raise ValueError(f"no template for {kind!r}; choose global, project or local")
    return _TEMPLATES[kind]


# --- dashboard appearance ---------------------------------------------------------------


def ui_defaults() -> dict[str, Any]:
    return _defaults(_SCHEMA["ui"])


def _overlay(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for name, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(name), dict):
            out[name] = _overlay(out[name], value)
        else:
            out[name] = copy.deepcopy(value)
    return out


def _valid_project(name: Any) -> bool:
    return isinstance(name, str) and PROJECT_NAME.fullmatch(name) is not None


class SettingsError(ValueError):
    """Values that were not accepted. `.problems` lists each one."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = list(problems)


def read_ui_overrides() -> dict[str, Any]:
    """What the dashboard's Settings page has saved: `{"global": {...}, "projects": {name: {...}}}`.

    The file is checked again on every read, and anything unacceptable in it is left out.
    """
    data = read_json(ui_overrides_path(), {})
    data = data if isinstance(data, dict) else {}
    saved_global = data.get("global")
    out: dict[str, Any] = {
        "version": 1,
        "global": validate_ui(saved_global)[0] if isinstance(saved_global, dict) else {},
        "projects": {},
    }
    projects = data.get("projects")
    for name, values in (projects if isinstance(projects, dict) else {}).items():
        if _valid_project(name) and isinstance(values, dict):
            clean = validate_ui(values)[0]
            if clean:
                out["projects"][name] = clean
    return out


def write_ui_overrides(
    scope: str, project: str | None, values: dict[str, Any] | None
) -> dict[str, Any]:
    """Replace the dashboard preferences saved for one scope, and return all of them.

    `scope` is `global`, or `project` with a project name. `values` is a whole
    or partial `[ui]` table and replaces what was saved for that scope; None
    clears it. Raises ValueError listing every problem, and writes nothing, if
    any value is unacceptable. Only appearance can be changed this way: the
    file this writes is never read for anything else.
    """
    problems = []
    if scope not in ("global", "project"):
        problems.append("scope must be 'global' or 'project'")
    if scope == "project" and not _valid_project(project):
        problems.append("a project scope needs a project name")
    clean: dict[str, Any] = {}
    if values is not None:
        if isinstance(values, dict):
            clean, found = validate_ui(values)
            problems += found
        else:
            problems.append("values must be a table of settings")
    if problems:
        raise SettingsError(problems)
    stored = read_ui_overrides()
    if scope == "global":
        stored["global"] = clean
    elif clean:
        stored["projects"][project] = clean
    else:
        stored["projects"].pop(project, None)
    atomic_write_json(ui_overrides_path(), stored)
    return stored


def _projects_dir(store: Path | None) -> Path:
    return (store if store is not None else load(quiet=True).store()) / "projects"


def register_project(name: str, settings: Settings, store: Path | None = None) -> None:
    """Tell the store how a project wants to look in the dashboard.

    The dashboard is not started inside a project directory, so each run start
    leaves the project's `[ui]` table, from `tt.toml` and `tt.local.toml`, at
    `<store>/projects/<name>.json`. Nothing else from those files is copied.
    """
    if settings.project_root is None or not _valid_project(name):
        return
    ui: dict[str, Any] = {}
    for layer in ("project", "local"):
        ui = _overlay(ui, settings.by_layer.get(layer, {}).get("ui", {}))
    directory = _projects_dir(store if store is not None else settings.store())
    target = safe_join(directory, f"{name}.json")
    if target is None:
        return
    previous = read_json(target, {})
    if isinstance(previous, dict) and previous.get("ui") == ui and previous.get("project") == name:
        return
    try:
        private_mkdir(directory)
        atomic_write_json(target, {"project": name, "ui": ui, "updated": now()})
    except OSError as exc:
        warn(f"could not record the project's dashboard settings ({type(exc).__name__})")


def registered_project_ui(name: str, store: Path | None = None) -> dict[str, Any]:
    """The `[ui]` table a project registered, checked again; empty if there is none."""
    if not _valid_project(name):
        return {}
    target = safe_join(_projects_dir(store), f"{name}.json")
    data = read_json(target, {}) if target is not None else {}
    ui = data.get("ui") if isinstance(data, dict) else None
    return validate_ui(ui)[0] if isinstance(ui, dict) else {}


def effective_ui(project: str | None = None, store: Path | None = None) -> dict[str, Any]:
    """The appearance the dashboard should use, for one project or for no project in particular.

    Later wins: defaults, `[ui]` in the global file, what the dashboard saved
    globally, what the project registered, what the dashboard saved for the
    project.
    """
    settings = load(quiet=True)
    overrides = read_ui_overrides()
    ui = _overlay(ui_defaults(), settings.by_layer.get("global", {}).get("ui", {}))
    ui = _overlay(ui, overrides["global"])
    if project is not None and _valid_project(project):
        ui = _overlay(ui, registered_project_ui(project, store))
        ui = _overlay(ui, overrides["projects"].get(project, {}))
    return ui
