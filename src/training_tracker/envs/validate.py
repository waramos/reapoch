"""Checking a request before anything is planned or run. Standard library only.

One function serves both callers. The command line passes what the user typed;
the dashboard passes what a browser sent, and is held to more: no index
address of its own, a location only below the store or a workspace root, and a
backend only from the built-in list.

Every problem is collected, so the answer lists all of them at once. Each is a
plain sentence. Looking at the disk happens here; `plan` never does.
"""

from __future__ import annotations

import os
import re
import stat
import unicodedata
from pathlib import Path
from typing import Any

from .. import settings
from .._util import is_link, is_windows_device, now
from ..launcher import config_cli
from . import gpu_targets, presets, registry, scaffold
from .model import (
    BACKENDS,
    DEFAULT_PYTHON,
    MARKER_FILE,
    MAX_PACKAGES,
    OLDEST_TRACKER_PYTHON,
    TOOLS,
    Machine,
    Project,
    Registration,
    Request,
)
from .planner import pixi_index_problem, plan
from .tools import SITES, batch_file_problem

NAME = registry.NAME
PYTHON = re.compile(r"3\.(9|1[0-9])")
BACKEND = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
# A requirement: a distribution name, optional extras in brackets, optional
# version specifiers. Nothing else: no address, no path, no option, no marker,
# no space. A name starts with a letter or a digit and a version with a digit,
# so no part starts with "-".
_WORD = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
_SPECIFIER = r"(?:==|~=|!=|<=|>=|<|>)[0-9][A-Za-z0-9.*+!_-]*"
PACKAGE = re.compile(rf"{_WORD}(?:\[{_WORD}(?:,{_WORD})*\])?(?:{_SPECIFIER}(?:,{_SPECIFIER})*)?")
# A name that ends like this is not taken for a distribution by pip and uv,
# but for a file in the directory they start in: an archive or a wheel, which
# is a path in everything but its spelling. The endings are pip's and uv's own.
_ARCHIVE_ENDINGS = (
    ".zip",
    ".whl",
    ".tar",
    ".tgz",
    ".tbz",
    ".txz",
    ".tlz",
    ".tar.gz",
    ".tar.bz2",
    ".tar.xz",
    ".tar.zst",
    ".tar.lz",
    ".tar.lzma",
)
INDEX_URL = re.compile(r"https?://[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+")
_ROOT_ID = re.compile(r"[0-9]{1,3}")
_MAX_PACKAGE_CHARS = 200
_MAX_PATH_CHARS = 1000
_MAX_URL_CHARS = 500
# How many directories a picker is shown at once.
MAX_DIRECTORIES = 500
# What no file name on Windows can hold, besides the separators and the colon.
_NEVER_IN_A_WINDOWS_NAME = frozenset('<>"|*?')

_DASHBOARD_FIELDS = (
    "gpu_target",
    "name",
    "tool",
    "python",
    "torch",
    "packages",
    "root",
    "path",
    "register_as",
    "project",
)
_COMMAND_FIELDS = (
    "gpu_target",
    "name",
    "tool",
    "python",
    "torch",
    "packages",
    "path",
    "in_store",
    "register_as",
    "project",
    "index_url",
    "target",
)


def _show(value: Any) -> str:
    """A value as it may be quoted in a message: short, and with nothing invisible in it."""
    if not isinstance(value, str):
        return f"a value of type {type(value).__name__}"
    return repr(value if len(value) <= 80 else value[:77] + "...")


def _has_control(text: str) -> bool:
    """True if the text holds a control, format or other character that cannot be seen."""
    return any(unicodedata.category(char).startswith("C") for char in text)


def _resolved(path: Path) -> Path:
    """The path with every link in it followed, whether or not all of it exists yet."""
    return Path(os.path.realpath(path))


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except (OSError, ValueError):
        return None


# --- one field at a time --------------------------------------------------------------


def _name(value: Any, problems: list[str]) -> str | None:
    if not isinstance(value, str) or not NAME.fullmatch(value):
        problems.append(
            "the name must start with a letter or a digit and hold at most 64 letters, "
            f"digits, '.', '_' or '-', not {_show(value)}"
        )
        return None
    if value.endswith(".") or is_windows_device(value):
        problems.append(f"the name {_show(value)} cannot be a directory name on Windows")
        return None
    return value


def _tool(value: Any, machine: Machine, problems: list[str]) -> str | None:
    if not isinstance(value, str) or value not in TOOLS:
        problems.append(f"the tool must be one of {', '.join(TOOLS)}, not {_show(value)}")
        return None
    tool = machine.tools.get(value)
    if tool is None or not tool.available:
        problems.append(f"{value} is not installed: it was not found on PATH (see {SITES[value]})")
    return value


def _own_python(machine: Machine) -> str | None:
    """The version of the interpreter running `tt`, as `3.14`."""
    venv = machine.tools.get("venv")
    parts = (venv.version or "").split(".") if venv else []
    return ".".join(parts[:2]) if len(parts) >= 2 else None


def _python(value: Any, tool: str | None, machine: Machine, problems: list[str]) -> str | None:
    if value is None:
        # venv builds on an interpreter that is already here: the one running tt.
        own = _own_python(machine)
        return own if tool == "venv" and own else DEFAULT_PYTHON
    if not isinstance(value, str) or not PYTHON.fullmatch(value):
        problems.append(
            f"the Python version must be written like 3.12, from 3.9 to 3.19, not {_show(value)}"
        )
        return None
    return value


def _interpreter(
    tool: str | None, python: str | None, machine: Machine, problems: list[str]
) -> str | None:
    """The interpreter venv is run with: the one running `tt`, or one found for the version."""
    if tool != "venv" or python is None:
        return None
    own = machine.tools.get("venv")
    if own is not None and python == _own_python(machine):
        return own.path
    found = machine.find_python(python)
    if found is None:
        problems.append(
            f"no Python {python} was found on this machine for venv to build on. Install it, "
            f"choose the version tt itself runs on ({_own_python(machine)}), or use uv, pixi, "
            "conda or mamba, which fetch Python themselves"
        )
    return found


def _torch(
    value: Any,
    machine: Machine,
    python: str | None,
    problems: list[str],
    with_target: bool = False,
) -> str:
    value = "none" if value is None else value
    if not isinstance(value, str) or value not in presets.NAMES:
        problems.append(
            f"the PyTorch build must be one of {', '.join(presets.NAMES)}, not {_show(value)}"
        )
        return "none"
    reason = presets.find(value, machine.platform, python, with_target)[1]
    if reason:
        problems.append(f"the {value} build of PyTorch cannot be used here: {reason}")
    return value


def _named_like_an_archive(requirement: str) -> bool:
    """True if the name of a requirement, without extras and versions, ends like an archive."""
    name = re.split(r"[\[=~!<>]", requirement, maxsplit=1)[0]
    return name.lower().endswith(_ARCHIVE_ENDINGS)


def _packages(value: Any, problems: list[str]) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        problems.append("the packages must be a list of requirements")
        return ()
    if len(value) > MAX_PACKAGES:
        problems.append(f"at most {MAX_PACKAGES} packages can be given, not {len(value)}")
    good = []
    for item in value[:MAX_PACKAGES]:
        if not (
            isinstance(item, str) and len(item) <= _MAX_PACKAGE_CHARS and PACKAGE.fullmatch(item)
        ):
            problems.append(
                f"the package {_show(item)} is not a plain requirement such as numpy, "
                "numpy>=2 or name[extra]==1.2: no addresses, paths, options or spaces"
            )
        elif _named_like_an_archive(item):
            problems.append(
                f"the package {_show(item)} is named like an archive or a wheel, which pip "
                "and uv would read as a file, not as the name of a distribution"
            )
        else:
            good.append(item)
    return tuple(good)


def _index_url(value: Any, dashboard: bool, problems: list[str]) -> str | None:
    if value is None:
        return None
    if dashboard:
        problems.append(
            "a package index of your own is accepted on the command line only; the dashboard "
            "uses the one of the PyTorch preset"
        )
        return None
    if not isinstance(value, str) or len(value) > _MAX_URL_CHARS or not INDEX_URL.fullmatch(value):
        problems.append(
            f"the package index must be an http or https address without spaces, not {_show(value)}"
        )
        return None
    return value


def _project_fields(
    value: Any, dashboard: bool, problems: list[str]
) -> tuple[str | None, bool, bool]:
    """The project's name, whether a git repository was asked for, and whether AGENTS.md is."""
    if not isinstance(value, dict):
        problems.append("the project must be empty or a table with a name")
        return None, False, True
    allowed = ("name",) if dashboard else ("name", "git", "agents_md")
    problems += [f"unknown project field {_show(key)}" for key in value if key not in allowed]
    name = value.get("name")
    git = False if dashboard else value.get("git", False)
    if not isinstance(name, str) or not settings.PROJECT_NAME.fullmatch(name):
        problems.append(
            "the project name must start with a letter or a digit and hold at most 64 "
            f"letters, digits, spaces, '.', '_' or '-', not {_show(name)}"
        )
        name = None
    if not isinstance(git, bool):
        problems.append("the project's git field must be true or false")
        git = False
    agents_md = True if dashboard else value.get("agents_md", True)
    if not isinstance(agents_md, bool):
        problems.append("the project's agents_md field must be true or false")
        agents_md = True
    return name, git, agents_md


# --- where it goes --------------------------------------------------------------------


def inside_root(root: Path, relative: Any) -> tuple[Path | None, str | None]:
    """The directory a relative path names below a workspace root, or why it is refused.

    The path uses `/`. Refused: anything that is not text, control characters,
    a backslash, a colon (a drive letter), an absolute path, an empty part, `.`
    and `..`, a part Windows would rename (a trailing dot or space) or read as
    a device, and any path that passes through a symbolic link or a junction
    below the root or does not resolve to a place inside it. An empty path is
    the root itself. The directory need not exist.
    """
    if not isinstance(relative, str) or len(relative) > _MAX_PATH_CHARS or _has_control(relative):
        return None, "the path must be text without control characters"
    shown = _show(relative)
    if "\\" in relative or ":" in relative:
        return None, f"the path {shown} must use / between directories and hold no colon"
    parts = relative.split("/") if relative else []
    for part in parts:
        if not part.strip(". "):
            return None, f"the path {shown} must be relative, without empty, '.' or '..' parts"
        if part != part.strip(" ") or part.endswith(".") or is_windows_device(part):
            return None, f"the path {shown} has a part that cannot be a directory name on Windows"
        if os.name == "nt" and _NEVER_IN_A_WINDOWS_NAME & set(part):
            # Said now: a job would only fail when it comes to creating the directory.
            return None, f"the path {shown} has a part that cannot be a directory name on Windows"
    try:
        base = root.resolve(strict=True)
    except (OSError, RuntimeError):
        return None, "the workspace root does not exist"
    if not base.is_dir():
        return None, "the workspace root is not a directory"
    current = base
    for part in parts:
        current = current / part
        info = _lstat(current)
        if info is None:
            break  # nothing exists from here on, so nothing from here on is a link
        if is_link(info):
            return None, f"the path {shown} passes through a link or a junction"
        if not stat.S_ISDIR(info.st_mode):
            return None, f"the path {shown} passes through something that is not a directory"
    # The directory as it is on disk, not as it was typed: Windows also knows
    # it by a short name (`LONGDI~1`) and by any spelling of its case, and what
    # is recorded has to be the path `tt env remove --delete` finds again.
    candidate = _resolved(base.joinpath(*parts))
    if not candidate.is_relative_to(base):
        return None, f"the path {shown} leaves the workspace root"
    return candidate, None


def list_directories(root: Path, relative: Any) -> tuple[list[dict[str, Any]], bool]:
    """The directories inside a directory below a workspace root, for a picker.

    Each is `{"name", "project"}`; `project` says whether it holds a `tt.toml`.
    Links, junctions and names that start with a dot are left out. At most
    `MAX_DIRECTORIES` are returned, in order of name; the second value says
    whether there were more. Raises ValueError with the reason if the path is
    refused by `inside_root` or is not a directory that exists.
    """
    directory, problem = inside_root(root, relative)
    if directory is None:
        raise ValueError(problem)
    if not registry.is_real_directory(directory):
        raise ValueError(f"the path {_show(relative)} is not a directory that exists")
    try:
        names = [
            entry.name
            for entry in os.scandir(directory)
            if not entry.name.startswith(".") and registry.is_real_directory(entry.path)
        ]
    except OSError as exc:
        raise ValueError(f"the path {_show(relative)} cannot be read") from exc
    names.sort(key=lambda name: (name.lower(), name))
    listed = [
        {"name": name, "project": (directory / name / settings.PROJECT_FILE).is_file()}
        for name in names[:MAX_DIRECTORIES]
    ]
    return listed, len(names) > MAX_DIRECTORIES


def _dashboard_directory(
    root: Any,
    path: Any,
    machine: Machine,
    name: str | None,
    project: bool,
    problems: list[str],
) -> Path | None:
    """The directory a root id and a path below that root name."""
    path = "" if path is None else path
    if root == "store":
        if path != "":
            problems.append(
                "with the store as the root the path must be empty: the environment goes "
                "to envs/NAME in the store"
            )
        if project:
            problems.append("a project needs a workspace root: the store holds environments only")
        return _resolved(machine.store / "envs" / name) if name else None
    if not isinstance(root, str) or not _ROOT_ID.fullmatch(root):
        problems.append('the root must be "store" or the id of a workspace root')
        return None
    if int(root) >= len(machine.roots):
        problems.append(
            f"there is no workspace root {root}: the projects.roots setting lists "
            f"{len(machine.roots)}"
        )
        return None
    directory, problem = inside_root(machine.roots[int(root)], path)
    if problem:
        problems.append(problem)
    return directory


def _command_directory(
    path: Any,
    in_store: Any,
    machine: Machine,
    name: str | None,
    project: bool,
    problems: list[str],
) -> tuple[Path | None, bool]:
    """The directory the command line names, and whether the environment goes inside it.

    Without a path the environment goes to its default place: inside the
    project `tt` was started in, or else to envs/NAME in the store. With
    `in_store` (`--in-store`) it goes to the store also inside a project.
    """
    if in_store is not None and not isinstance(in_store, bool):
        problems.append("in_store must be true or false")
    elif in_store and (path is not None or project):
        problems.append(
            "--in-store says where the environment goes, so it is given without a path "
            "and without a project"
        )
    if path is None:
        if project:
            problems.append("a project needs a directory")
            return None, True
        if machine.project_root is not None and in_store is not True:
            return _resolved(machine.project_root), True
        return (_resolved(machine.store / "envs" / name) if name else None), False
    if not isinstance(path, str) or not path or len(path) > _MAX_PATH_CHARS or _has_control(path):
        problems.append("the path must be text without control characters")
        return None, project
    try:
        given = Path(path).expanduser()
    except (RuntimeError, ValueError):
        problems.append(f"the path {_show(path)} starts with a home directory that is not known")
        return None, project
    if machine.platform == "win32" and any(is_windows_device(part) for part in given.parts):
        problems.append(f"the path {_show(path)} names a Windows device, not a directory")
        return None, project
    return _resolved(given if given.is_absolute() else machine.cwd / given), project


def _default_place(tool: str, directory: Path) -> Path:
    """Where an environment goes inside a project directory."""
    if tool == "pixi":
        return directory  # the environment is the default one of the pixi workspace there
    return directory / (".venv" if tool in ("uv", "venv") else ".conda")


def _arrived_with_the_directory(location: Path, problems: list[str]) -> None:
    """What the dashboard refuses in a directory that is already there, for pixi.

    A `pixi.toml` or `pixi.lock` decides which channels, package indexes and
    dependencies pixi installs, a dependency by path included, which is built
    by running its own code. The directory may have arrived from elsewhere,
    and a request from a browser names no package index and no program. pixi
    also adds lines to `.gitignore` and `.gitattributes`: one that is a link
    would be written to wherever it leads, which may be outside the root.
    """
    for name in ("pixi.toml", "pixi.lock"):
        if os.path.lexists(location / name):
            problems.append(
                f"{location} already has a {name}, which decides what pixi installs and where "
                "from. The dashboard creates a pixi environment only where it writes the "
                "manifest itself. Choose a directory without one, or read the file and run "
                "`tt env create NAME --tool pixi` in that directory"
            )
            return
    for name in (".gitignore", ".gitattributes"):
        info = _lstat(location / name)
        if info is not None and is_link(info):
            problems.append(
                f"{location / name} is a link, and pixi would write to the file it leads to"
            )


def _check_location(tool: str, location: Path, dashboard: bool, problems: list[str]) -> bool:
    """Look at what is where the environment will go. True if a pixi.toml is already there."""
    if tool != "pixi":
        if os.path.lexists(location):
            problems.append(
                f"{location} already exists: an environment is created in a directory that "
                "does not exist yet"
            )
        return False
    if not os.path.lexists(location):
        return False
    if not registry.is_real_directory(location):
        problems.append(f"{location} is not a directory")
        return False
    if os.path.lexists(location / ".pixi") or os.path.lexists(location / MARKER_FILE):
        problems.append(f"{location} already holds a pixi environment")
    if dashboard:
        _arrived_with_the_directory(location, problems)
    manifest = (location / "pixi.toml").is_file()
    if not manifest and os.path.lexists(location / "pyproject.toml"):
        problems.append(
            f"{location} has a pyproject.toml, where pixi would keep its settings instead of "
            "writing a pixi.toml, and the tracker handles a pixi.toml only. Choose another "
            "directory"
        )
    return manifest


def _check_project(directory: Path, problems: list[str], warnings: list[str]) -> tuple[str, ...]:
    """Look at a project directory. Returns the files that are there already and stay."""
    if not os.path.lexists(directory):
        return ()
    if not registry.is_real_directory(directory):
        problems.append(f"{directory} is not a directory")
        return ()
    if os.path.lexists(directory / settings.PROJECT_FILE):
        problems.append(f"{directory} is a project already: it has a {settings.PROJECT_FILE}")
    kept = tuple(name for name in scaffold.FILES[1:] if os.path.lexists(directory / name))
    for name in kept:
        hint = "; make sure it lists tt.local.toml" if name == ".gitignore" else ""
        warnings.append(f"{directory} already has a {name}, which is left as it is{hint}")
    return kept


def _project(
    name: str | None,
    git: bool,
    directory: Path | None,
    machine: Machine,
    problems: list[str],
    warnings: list[str],
    agents_md: bool = True,
) -> Project | None:
    if git and machine.git is None:
        problems.append("git is not installed: it was not found on PATH")
    if directory is None or name is None:
        return None
    kept = _check_project(directory, problems, warnings)
    if not agents_md and scaffold.AGENTS_FILE not in kept:
        # Asked to leave it out: planned like a file that is there already, without the warning.
        kept = (*kept, scaffold.AGENTS_FILE)
    return Project(name, str(directory), machine.git if git else None, kept)


# --- registering for a backend ---------------------------------------------------------


def _registration(
    data: dict[str, Any],
    machine: Machine,
    dashboard: bool,
    new_project: Path | None,
    problems: list[str],
) -> Registration | None:
    """Where `register_as` is written. `new_project` is the directory of a project being made."""
    backend = data.get("register_as")
    target = None if dashboard else data.get("target")
    if backend is None:
        if target is not None:
            problems.append(
                "--global and --local choose the file --register-as writes to; "
                "give --register-as too"
            )
        return None
    if not isinstance(backend, str) or not BACKEND.fullmatch(backend):
        problems.append(
            "the backend to register for must be a name of at most 64 letters, digits, "
            f"'_' or '-', not {_show(backend)}"
        )
        return None
    key = f"backends.environments.{backend}"
    if dashboard:
        # A browser may write this one machine setting, to the user's own file only.
        if backend not in BACKENDS:
            problems.append(f"the backend to register for must be one of {', '.join(BACKENDS)}")
            return None
        return Registration(backend, "global", str(machine.config_dir / settings.GLOBAL_FILE))
    if target not in (None, "global", "local"):
        problems.append("the settings file to register in must be global or local")
        return None
    if new_project is not None and target != "global":
        # The environment is the new project's own, so its setting goes to that
        # project's local file: not to the project the command was typed in,
        # and not to a directory that is no project at all.
        layer, file = "local", new_project / settings.LOCAL_FILE
    else:
        layer, file = config_cli.target_file(target, key)
    try:
        # What `tt config set` would refuse is refused before anything is created.
        config_cli.approval_needed(layer, file, key)
    except ValueError as exc:
        problems.append(f"the environment cannot be registered for {backend}: {exc}")
    return Registration(backend, layer, str(file))


def _taken_by_a_backend(name: str, entry: Any, register: Registration | None) -> str | None:
    """Why an environment may not be called `name`, if a backend of that name has another one.

    An environment that was set up by hand is listed under the name of its
    backend. Two rows of one name could not be told apart: `tt env check` and
    `tt env remove` would always mean the one the tracker created.
    """
    configured = settings.load(quiet=True).get("backends.environments") or {}
    taking_over = register is not None and register.backend == name
    if name not in configured or taking_over or registry.same_environment(configured[name], entry):
        return None
    return (
        f"{name} is the name of a backend that has another environment in the settings, and "
        "the two could not be told apart by name (tt env list). Choose another name, or "
        f"register the new environment for backend {name}, which then takes the place of the "
        "other"
    )


def _warnings(
    python: str, torch: str, register: Registration | None, machine: Machine
) -> list[str]:
    found = []
    if tuple(int(part) for part in python.split(".")) < OLDEST_TRACKER_PYTHON:
        found.append(
            f"Python {python} is older than Reapoch supports (3.11): a script in "
            "this environment will not be able to import it."
        )
    if torch in ("cuda", "rocm", "xpu"):
        warning = presets.hardware_warning(torch, machine.find_gpu())
        if warning:
            found.append(warning)
    configured = settings.load(quiet=True).get("backends.environments") or {}
    if register and register.backend in configured:
        found.append(
            f"Backend {register.backend} already has an environment in the settings; "
            "this one takes its place."
        )
    return found


def _gpu_target(
    value: Any, torch: str, machine: Machine, problems: list[str], warnings: list[str]
) -> str | None:
    platform = machine.platform
    if torch != "rocm" or platform not in ("win32", "linux"):
        if value is not None:
            problems.append("--gpu-target is only used with --torch rocm, on Windows and Linux")
        return None
    if value is None and platform == "linux":
        # PyTorch's own build is the default on Linux. It has no GPU code for
        # some cards, and with it every operation on such a card fails.
        gpu = machine.find_gpu()
        looks_like = gpu_targets.from_gpu_name(gpu, platform) or gpu_targets.from_pci_name(gpu)
        if looks_like and looks_like not in gpu_targets.PYTORCH_ROCM_TARGETS:
            warnings.append(
                f"This GPU ({gpu}) looks like {looks_like}, and PyTorch's own ROCm build has "
                f"no GPU code for {looks_like}: every operation on the GPU would fail. Add "
                f"--gpu-target {looks_like} to install AMD's build, which has."
            )
        return None
    if value is None:
        gpu = machine.find_gpu()
        value = gpu_targets.from_gpu_name(gpu)
        if value is None:
            problems.append(
                "the GPU name could not be recognised for Windows ROCm; give "
                f"--gpu-target gfxNNNN using AMD's lookup table: {gpu_targets.LOOKUP_URL}"
            )
            return None
        warnings.append(f"Recognised GPU {gpu}; selected target {value}.")
    problem = gpu_targets.target_problem(value, platform)
    if problem:
        problems.append(problem)
        return None
    warnings.append(f"{'Windows' if platform == 'win32' else 'Linux'} ROCm GPU target: {value}.")
    preset = presets.find("rocm", platform, with_target=True)[0]
    warnings.append(preset.note)
    warning = gpu_targets.target_warning(value, platform)
    if warning:
        warnings.append(warning)
    return value


# --- the whole request -----------------------------------------------------------------


def validate_project(
    directory: Any, name: Any, git: bool, machine: Machine, agents_md: bool = True
) -> tuple[Project | None, list[str], list[str]]:
    """Check a request for a project without an environment: `tt project new DIR`.

    Returns the project, the problems and the warnings. Without a name the
    project is called after its directory.
    """
    problems: list[str] = []
    warnings: list[str] = []
    place, _ = _command_directory(directory, None, machine, None, True, problems)
    if name is None and place is not None:
        name = place.name
    checked = None
    if name is not None:
        checked, _, _ = _project_fields({"name": name}, False, problems)
    project = _project(checked, git, place, machine, problems, warnings, agents_md)
    return (None if problems else project), problems, warnings


def validate_request(
    data: Any, machine: Machine, *, dashboard: bool = False, created: float | None = None
) -> tuple[Request | None, list[str]]:
    """Check a request to create an environment. Returns it validated, or every problem.

    `data` has the fields the dashboard sends: `name`, `tool`, `python`,
    `torch`, `gpu_target`, `packages`, `root`, `path`, `register_as` and `project`. From the
    command line (`dashboard=False`) there is no `root`: `path` is a path as
    typed, or missing for the default place, which `in_store` makes the store
    also inside a project. The command line may also give `index_url`,
    `target` (`global` or `local`, for the registration) and `git` inside
    `project`.

    The second value lists every problem as a plain sentence; it is empty
    exactly when the first is a request. Warnings are in the request.
    """
    if not isinstance(data, dict):
        return None, ["a request must be a table of fields"]
    problems: list[str] = []
    warnings: list[str] = []
    fields = _DASHBOARD_FIELDS if dashboard else _COMMAND_FIELDS
    problems += [
        f"unknown field {_show(key)}"
        for key in data
        if key not in fields and not (dashboard and key == "index_url")
    ]

    name = _name(data.get("name"), problems)
    tool = _tool(data.get("tool"), machine, problems)
    python = _python(data.get("python"), tool, machine, problems)
    interpreter = _interpreter(tool, python, machine, problems)
    torch = _torch(data.get("torch"), machine, python, problems, data.get("gpu_target") is not None)
    gpu_target = _gpu_target(data.get("gpu_target"), torch, machine, problems, warnings)
    packages = _packages(data.get("packages"), problems)
    index_url = _index_url(data.get("index_url"), dashboard, problems)
    failure = gpu_targets.stable_failure(gpu_target, machine.platform)
    if failure and not index_url:
        warnings.append(
            f"{failure}. This environment is made from AMD's nightly channel instead "
            f"({gpu_targets.NIGHTLY_INDEX}). A nightly build changes from day to day: run "
            "`tt doctor --smoke` in the new environment before training in it, and keep an "
            "environment that passed. --index-url chooses another channel."
        )

    # Where it goes: the directory the request names, and the environment in it.
    root, path = data.get("root"), data.get("path")
    if isinstance(root, int) and not isinstance(root, bool):
        root = str(root)
    wants_project = data.get("project") is not None
    if dashboard:
        directory = _dashboard_directory(root, path, machine, name, wants_project, problems)
        inside = wants_project
    else:
        directory, inside = _command_directory(
            path, data.get("in_store"), machine, name, wants_project, problems
        )
    project = None
    if wants_project:
        project_name, git, agents_md = _project_fields(data["project"], dashboard, problems)
        project = _project(project_name, git, directory, machine, problems, warnings, agents_md)
    register = _registration(
        data, machine, dashboard, directory if wants_project else None, problems
    )
    location = None
    has_manifest = False
    if directory is not None and tool is not None:
        location = _default_place(tool, directory) if inside else directory
        has_manifest = _check_location(tool, location, dashboard, problems)
    # A pixi.toml that was there says which Python it wants. That stays, unless
    # a version was asked for by name; then it is replaced, and that is said.
    keeps_python = has_manifest and data.get("python") is None
    if has_manifest and not keeps_python and python is not None:
        warnings.append(
            f"{location / 'pixi.toml'} is already there: --python {python} replaces the "
            "Python requirement its manifest has."
        )

    # What only shows when the fields are put together.
    preset = presets.find(torch, machine.platform, python, gpu_target is not None)[0]
    has_torch = bool(preset and preset.packages)
    if index_url and not has_torch and not packages:
        problems.append("a package index was given, but there is nothing to install from it")
    uses_index = bool(index_url) or (has_torch and bool(preset.index_url))
    pixi = machine.tools.get("pixi")
    if tool == "pixi" and uses_index and pixi is not None and pixi.available:
        problem = pixi_index_problem(pixi)
        if problem:
            problems.append(problem)
    unusable = registry.unusable(machine.registry)
    if unusable:
        problems.append(f"{unusable}; move it away and try again")
    elif name is not None and name in registry.read(machine.registry):
        problems.append(
            f"an environment called {name} is recorded already (tt env list); remove it "
            "first, or choose another name"
        )
    if name is not None and tool is not None and location is not None:
        entry = registry.entry_for(tool, str(location), machine.platform)
        taken = _taken_by_a_backend(name, entry, register)
        if taken:
            problems.append(taken)

    if problems:
        return None, problems
    request = Request(
        name=name,
        tool=tool,
        python=python,
        torch=torch,
        gpu_target=gpu_target,
        packages=packages,
        location=str(location),
        platform=machine.platform,
        created=now() if created is None else created,
        registry=str(machine.registry),
        index_url=index_url,
        interpreter=interpreter,
        has_manifest=has_manifest,
        keeps_python=keeps_python,
        register=register,
        project=project,
        root=root if dashboard else None,
        path=(path or "") if dashboard else "",
        warnings=tuple(warnings + _warnings(python, torch, register, machine)),
    )
    # A plan that cannot be made, or that would hand a batch file an argument
    # cmd.exe acts on, is a problem of the request too.
    try:
        steps = plan(request, machine.tools)
    except ValueError as exc:
        return None, [str(exc)]
    problems = list(
        dict.fromkeys(
            problem
            for step in steps
            if step.kind == "run" and (problem := batch_file_problem(step.argv))
        )
    )
    return (None, problems) if problems else (request, [])
