"""From a request to the steps that carry it out. Standard library only.

`plan` is pure: it reads no file, starts no program and asks no network. What
it returns is everything that will happen, in order, so the same list can be
printed by `--dry-run`, shown in the dashboard, checked by a test and run.

No shell is involved anywhere. A `run` step is an argument list whose first
element is the absolute path of the tool or interpreter.

How each tool is driven, and where that was checked:

    uv      `uv venv --help` and `uv pip install --help` of uv 0.13.6.
    pixi    `pixi init --help` and `pixi add --help` of pixi 0.76.2, and
            https://pixi.sh/latest/reference/cli/pixi/add/.
    venv    https://docs.python.org/3/library/venv.html
    conda   https://docs.conda.io/projects/conda/en/stable/commands/create.html
    mamba   https://mamba.readthedocs.io/en/latest/user_guide/mamba.html; it
            takes conda's `create` options.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from collections.abc import Mapping

from .. import settings
from .._tomledit import format_key, format_value
from . import presets, registry, scaffold
from .model import MARKER_FILE, Project, Request, Step, Tool
from .tools import version_tuple

# `uv pip install --default-index` replaced `--index-url` in uv 0.4.23, which
# still accepts the old spelling but calls it deprecated.
UV_DEFAULT_INDEX_SINCE = (0, 4, 23)
# `pixi add --pypi --index URL` exists from pixi 0.70.1. Before that a package
# index could only be written into the manifest by hand.
PIXI_INDEX_SINCE = (0, 70, 1)
# Characters that mean nothing to cmd.exe or PowerShell, so need no quotes when shown.
_PLAIN_ON_WINDOWS = re.compile(r"[A-Za-z0-9_\-./\\:=+,@~]+")


def _program(tools: Mapping[str, Tool], name: str) -> str:
    tool = tools.get(name)
    if tool is None or tool.path is None:
        raise ValueError(f"{name} is not installed: it was not found on PATH")
    return tool.path


def pixi_index_problem(tool: Tool | None) -> str | None:
    """Why this pixi cannot add a package from another package index, if it cannot."""
    version = version_tuple(tool.version if tool else None)
    since = ".".join(str(part) for part in PIXI_INDEX_SINCE)
    if version is None:
        return (
            "pixi did not say its version, so it is not known whether it can take a package "
            f"from another package index (pixi add --index, from pixi {since}); use another tool"
        )
    if version < PIXI_INDEX_SINCE:
        return (
            f"pixi {tool.version} cannot take a package from another package index on the "
            f"command line: that needs pixi {since} or newer. Update pixi, or use another tool"
        )
    return None


# --- what gets installed --------------------------------------------------------------


def _installs(request: Request) -> list[tuple[str, tuple[str, ...], str | None]]:
    """The installs to make, each as (label, packages, package index or None).

    PyTorch comes first and from its own index, the extra packages after it
    from the default index, because PyTorch's index does not carry them. An
    index given on the command line takes the place of the preset's; without a
    preset it is where the extra packages come from.
    """
    preset, reason = presets.find(request.torch, request.platform, request.python)
    if preset is None:
        raise ValueError(f"the {request.torch} build of PyTorch cannot be used here: {reason}")
    installs = []
    if preset.packages:
        index = request.index_url or preset.index_url
        installs.append(("Install PyTorch", preset.packages, index))
    if request.packages:
        index = None if preset.packages else request.index_url
        installs.append(("Install the extra packages", request.packages, index))
    return installs


def _pip(interpreter: str, packages: tuple[str, ...], index: str | None) -> tuple[str, ...]:
    options = ("--index-url", index) if index else ()
    return (interpreter, "-m", "pip", "install", *options, *packages)


# --- one function per tool: the steps that create, and the steps that fill -------------


def _venv(request: Request, tools: Mapping[str, Tool], cwd: str) -> tuple[list[Step], list[Step]]:
    interpreter = request.interpreter or _program(tools, "venv")
    inside = registry.interpreter_in("venv", request.location, request.platform)
    create = [
        Step(
            "run",
            "Create the environment",
            argv=(interpreter, "-m", "venv", request.location),
            cwd=cwd,
        )
    ]
    fill = [
        Step("run", label, argv=_pip(inside, packages, index), cwd=cwd)
        for label, packages, index in _installs(request)
    ]
    return create, fill


def _uv(request: Request, tools: Mapping[str, Tool], cwd: str) -> tuple[list[Step], list[Step]]:
    uv = _program(tools, "uv")
    inside = registry.interpreter_in("uv", request.location, request.platform)
    version = version_tuple(tools["uv"].version)
    # An unknown version gets the older spelling, which every uv accepts.
    flag = "--default-index" if version and version >= UV_DEFAULT_INDEX_SINCE else "--index-url"
    create = [
        Step(
            "run",
            "Create the environment",
            argv=(uv, "venv", request.location, "--python", request.python),
            cwd=cwd,
        )
    ]
    fill = []
    for label, packages, index in _installs(request):
        options = (flag, index) if index else ()
        argv = (uv, "pip", "install", "--python", inside, *options, *packages)
        fill.append(Step("run", label, argv=argv, cwd=cwd))
    return create, fill


def _pixi(request: Request, tools: Mapping[str, Tool], cwd: str) -> tuple[list[Step], list[Step]]:
    pixi = _program(tools, "pixi")
    manifest = registry.entry_for("pixi", request.location, request.platform)["manifest"]
    add = (pixi, "add", "--manifest-path", manifest)
    create = []
    if not request.has_manifest:
        create.append(
            Step("run", "Create pixi.toml", argv=(pixi, "init", request.location), cwd=cwd)
        )
    fill = [
        Step(
            "run",
            "Create the environment",
            argv=(*add, f"python={request.python}.*"),
            cwd=cwd,
        )
    ]
    for label, packages, index in _installs(request):
        if index:
            problem = pixi_index_problem(tools.get("pixi"))
            if problem:
                raise ValueError(problem)
        options = ("--index", index) if index else ()
        fill.append(Step("run", label, argv=(*add, "--pypi", *options, *packages), cwd=cwd))
    return create, fill


def _conda(request: Request, tools: Mapping[str, Tool], cwd: str) -> tuple[list[Step], list[Step]]:
    program = _program(tools, request.tool)
    inside = registry.interpreter_in(request.tool, request.location, request.platform)
    # pip is asked for by name: conda-forge's python package no longer brings it.
    argv = (program, "create", "--yes", "--prefix", request.location, f"python={request.python}")
    create = [Step("run", "Create the environment", argv=(*argv, "pip"), cwd=cwd)]
    fill = [
        Step("run", label, argv=_pip(inside, packages, index), cwd=cwd)
        for label, packages, index in _installs(request)
    ]
    return create, fill


_TOOLS = {"venv": _venv, "uv": _uv, "pixi": _pixi, "conda": _conda, "mamba": _conda}


# --- the project, the records and the registration --------------------------------------


def _join(platform: str, *parts: str) -> str:
    return registry.paths_of(platform).join(*parts)


def _last_part(path: str) -> str:
    """The file name of a path written with either kind of slash."""
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def project_steps(project: Project, platform: str) -> list[Step]:
    """Create a project directory with its tt.toml, train.py and .gitignore."""
    labels = {
        settings.PROJECT_FILE: "Write tt.toml, the project's settings",
        "train.py": "Write train.py, a small instrumented training script",
        ".gitignore": "Write .gitignore, which keeps tt.local.toml and environments out of git",
    }
    steps = [Step("mkdir", "Create the project directory", path=project.directory)]
    for name in scaffold.FILES:
        if name in project.skip:
            continue
        steps.append(
            Step(
                "write",
                labels[name],
                path=_join(platform, project.directory, name),
                text=scaffold.file_text(name, project.name),
            )
        )
    if project.git:
        steps.append(
            Step(
                "run",
                "Start a git repository",
                argv=(project.git, "init", project.directory),
                cwd=project.directory,
            )
        )
    return steps


def _records(request: Request) -> list[Step]:
    """Write the marker into the environment and the environment into the registry."""
    entry = registry.entry_for(request.tool, request.location, request.platform)
    # For pixi the marker also says which files may go when the environment is
    # removed: the manifest and its lock file, unless the manifest was there before.
    made_manifest = request.tool == "pixi" and not request.has_manifest
    created = ("pixi.toml", "pixi.lock") if made_manifest else ()
    record = {
        "tool": request.tool,
        "path": request.location,
        "python": request.python,
        "torch": request.torch,
        "created": request.created,
        "entry": entry,
    }
    return [
        Step(
            "write",
            "Mark the directory as created by the tracker",
            path=_join(request.platform, request.location, MARKER_FILE),
            text=registry.marker_text(request.tool, request.name, request.created, created),
        ),
        Step(
            "write",
            "Record the environment in the tracker's list",
            path=request.registry,
            text=json.dumps({request.name: record}, indent=2) + "\n",
        ),
    ]


def _registration(request: Request) -> Step:
    """Write the machine setting that makes a backend use the environment."""
    register = request.register
    key = ("backends", "environments", register.backend)
    entry = registry.entry_for(request.tool, request.location, request.platform)
    return Step(
        "write",
        f"Use the environment for backend {register.backend}: set {'.'.join(key)} in "
        f"{_last_part(register.file)} ({register.layer})",
        path=register.file,
        text=f"{format_key(key)} = {format_value(entry)}\n",
    )


def plan(request: Request, tools: Mapping[str, Tool]) -> list[Step]:
    """Every step that creates the environment a request asks for.

    In order: the project's files, if a project was asked for; the tool's own
    command that makes the directory; the marker and the registry entry, so
    that whatever fails afterwards can still be removed with `tt env remove`;
    the installs; and last the registration for a backend. Raises ValueError
    when a tool cannot do what the request needs.
    """
    parent = registry.paths_of(request.platform).dirname(request.location)
    if request.project is not None:
        steps = project_steps(request.project, request.platform)
        cwd = request.project.directory
    else:
        steps = [Step("mkdir", "Create the directory the environment goes into", path=parent)]
        cwd = parent
    create, fill = _TOOLS[request.tool](request, tools, cwd)
    steps += create + _records(request) + fill
    if request.register is not None:
        steps.append(_registration(request))
    return steps


# --- showing a plan ---------------------------------------------------------------------


def _quoted_for_windows(argument: str) -> str:
    """An argument in double quotes, unless it is made of characters no Windows shell reads.

    `numpy>=2` typed as it stands would send output to a file called `=2`.
    """
    text = subprocess.list2cmdline([argument])
    if text.startswith('"') or _PLAIN_ON_WINDOWS.fullmatch(argument):
        return text
    return f'"{text}"'


def command_text(argv: tuple[str, ...] | list[str], platform: str) -> str:
    """One command as it could be typed: for showing only, nothing is ever run from this text."""
    if platform == "win32":
        return " ".join(_quoted_for_windows(argument) for argument in argv)
    return shlex.join(argv)


def describe(step: Step, platform: str) -> str:
    """One line for `--dry-run`: the exact command, or a comment for what is not a command."""
    if step.kind == "run":
        return command_text(step.argv, platform)
    if step.kind == "mkdir":
        return f"# create the directory {step.path}"
    return f"# write {step.path}: {step.label}"


def bare_name(program: str) -> str:
    """`uv` for `C:/tools/uv.exe`: a program without its directory and Windows suffix."""
    name = _last_part(program)
    for suffix in (".exe", ".bat", ".cmd"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return name


def step_dict(step: Step) -> dict[str, object]:
    """A step in the shape the dashboard is sent: the tool by its bare name, without the text."""
    argv = list(step.argv)
    if argv:
        argv[0] = bare_name(argv[0])
    return {"kind": step.kind, "label": step.label, "argv": argv, "path": step.path}


def equivalent_command(request: Request) -> list[str]:
    """The `tt` command that asks for the same thing as a request.

    A dashboard that may not run anything offers this to copy. A location in
    the store is the command's own default, so it is not spelled out.
    """
    if request.project is not None:
        command = ["tt", "project", "new", request.project.directory]
        command += ["--name", request.project.name, "--env-name", request.name]
    else:
        command = ["tt", "env", "create", request.name]
    command += ["--tool", request.tool, "--python", request.python, "--torch", request.torch]
    if request.project is None and request.root != "store":
        command += ["--path", request.location]
    for package in request.packages:
        command += ["--with", package]
    if request.index_url:
        command += ["--index-url", request.index_url]
    if request.register is not None:
        command += ["--register-as", request.register.backend]
    return command
