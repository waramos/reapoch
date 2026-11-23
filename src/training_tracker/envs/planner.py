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
from . import gpu_targets, presets, registry, scaffold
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
# The same for text that is pasted. A backslash and a tilde are quoted there
# too: a bash on Windows reads both when they stand without quotes.
_PLAIN_TO_PASTE = re.compile(r"[A-Za-z0-9_\-./:=+,@]+")
# What no quoting protects in both Windows shells at once. Inside double quotes
# PowerShell still expands `$` and a backtick, and cmd.exe still expands `%`.
# cmd.exe does not know single quotes, and a double quote ends its quoting.
_NEVER_ON_WINDOWS = frozenset('$`%"')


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
    preset, reason = presets.find(
        request.torch, request.platform, request.python, request.gpu_target is not None
    )
    if preset is None:
        raise ValueError(f"the {request.torch} build of PyTorch cannot be used here: {reason}")
    installs = []
    if preset.packages:
        packages = preset.packages
        if preset.needs_gpu_target:
            problem = gpu_targets.target_problem(request.gpu_target, request.platform)
            if problem:
                raise ValueError(problem)
            if request.tool not in ("uv", "venv"):
                build = "Windows ROCm" if request.platform == "win32" else "AMD's ROCm build"
                raise ValueError(
                    f"{build} with {request.tool} is not supported by this planner; "
                    "use --tool uv or --tool venv, which install AMD's extras and their "
                    "dependencies from its aggregate index"
                )
            packages = tuple(package.format(gpu_target=request.gpu_target) for package in packages)
        index = request.index_url or preset.index_url
        if not request.index_url and gpu_targets.stable_failure(
            request.gpu_target, request.platform
        ):
            # The stable release is known not to train on this target (envs/gpu_targets.py).
            index = gpu_targets.NIGHTLY_INDEX
        installs.append(("Install PyTorch", packages, index))
    if request.packages:
        index = None if preset.packages else request.index_url
        installs.append(("Install the extra packages", request.packages, index))
    return installs


def _module(interpreter: str, python: str, *arguments: str) -> tuple[str, ...]:
    """`PYTHON -m ...`, with the working directory kept off the module search path.

    For `-m` Python searches the directory it is started in before its own
    library, so a `venv.py` or a `logging.py` lying there would be run. The
    runner starts every command in an empty directory of its own. `-P` says
    the same once more to Python itself, which knows the option from 3.11.
    """
    newer = tuple(int(part) for part in python.split(".")) >= (3, 11)
    return (interpreter, *(("-P",) if newer else ()), "-m", *arguments)


def _pip(
    interpreter: str, python: str, packages: tuple[str, ...], index: str | None
) -> tuple[str, ...]:
    options = ("--index-url", index) if index else ()
    return _module(interpreter, python, "pip", "install", *options, *packages)


# --- one function per tool: the steps that create, and the steps that fill -------------


def _venv(request: Request, tools: Mapping[str, Tool]) -> tuple[list[Step], list[Step]]:
    interpreter = request.interpreter or _program(tools, "venv")
    inside = registry.interpreter_in("venv", request.location, request.platform)
    argv = _module(interpreter, request.python, "venv", request.location)
    create = [Step("run", "Create the environment", argv=argv)]
    fill = [
        Step("run", label, argv=_pip(inside, request.python, packages, index))
        for label, packages, index in _installs(request)
    ]
    return create, fill


def _uv(request: Request, tools: Mapping[str, Tool]) -> tuple[list[Step], list[Step]]:
    uv = _program(tools, "uv")
    inside = registry.interpreter_in("uv", request.location, request.platform)
    version = version_tuple(tools["uv"].version)
    # An unknown version gets the older spelling, which every uv accepts.
    flag = "--default-index" if version and version >= UV_DEFAULT_INDEX_SINCE else "--index-url"
    argv = (uv, "venv", request.location, "--python", request.python)
    create = [Step("run", "Create the environment", argv=argv)]
    fill = []
    for label, packages, index in _installs(request):
        options = (flag, index) if index else ()
        argv = (uv, "pip", "install", "--python", inside, *options, *packages)
        fill.append(Step("run", label, argv=argv))
    return create, fill


def _pixi(request: Request, tools: Mapping[str, Tool]) -> tuple[list[Step], list[Step]]:
    pixi = _program(tools, "pixi")
    manifest = registry.entry_for("pixi", request.location, request.platform)["manifest"]
    add = (pixi, "add", "--manifest-path", manifest)
    create = []
    if not request.has_manifest:
        create.append(Step("run", "Create pixi.toml", argv=(pixi, "init", request.location)))
    if request.keeps_python:
        # `pixi add python=...` would replace the Python the project's own manifest asks for.
        argv = (pixi, "install", "--manifest-path", manifest)
    else:
        argv = (*add, f"python={request.python}.*")
    fill = [Step("run", "Create the environment", argv=argv)]
    for label, packages, index in _installs(request):
        if index:
            problem = pixi_index_problem(tools.get("pixi"))
            if problem:
                raise ValueError(problem)
        options = ("--index", index) if index else ()
        fill.append(Step("run", label, argv=(*add, "--pypi", *options, *packages)))
    return create, fill


def _conda(request: Request, tools: Mapping[str, Tool]) -> tuple[list[Step], list[Step]]:
    program = _program(tools, request.tool)
    inside = registry.interpreter_in(request.tool, request.location, request.platform)
    # pip is asked for by name: conda-forge's python package no longer brings it.
    argv = (program, "create", "--yes", "--prefix", request.location, f"python={request.python}")
    create = [Step("run", "Create the environment", argv=(*argv, "pip"))]
    fill = [
        Step("run", label, argv=_pip(inside, request.python, packages, index))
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
    """Create a project directory with its tt.toml, train.py, .gitignore and AGENTS.md."""
    labels = {
        settings.PROJECT_FILE: "Write tt.toml, the project's settings",
        "train.py": "Write train.py, a small instrumented training script",
        ".gitignore": "Write .gitignore, which keeps tt.local.toml and environments out of git",
        scaffold.AGENTS_FILE: "Write AGENTS.md, instructions and a training contract for agents",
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
        argv = (project.git, "init", project.directory)
        steps.append(Step("run", "Start a git repository", argv=argv))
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
        # Empty when it is not known: a manifest that was there decides it.
        "python": "" if request.keeps_python else request.python,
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

    No command is given a directory to start in. Every path in an argument
    list is absolute, and the runner starts each command in an empty directory
    of its own: never in the project or beside the environment, where files
    that arrived from elsewhere may lie (see `runner.work_directory`).
    """
    if request.project is not None:
        steps = project_steps(request.project, request.platform)
    else:
        parent = registry.paths_of(request.platform).dirname(request.location)
        steps = [Step("mkdir", "Create the directory the environment goes into", path=parent)]
    create, fill = _TOOLS[request.tool](request, tools)
    steps += create + _records(request) + fill
    if request.register is not None:
        steps.append(_registration(request))
    return steps


# --- showing a plan ---------------------------------------------------------------------


def _quoted_for_windows(argument: str, plain: re.Pattern[str] = _PLAIN_ON_WINDOWS) -> str:
    """An argument in double quotes, unless it is made of characters no Windows shell reads.

    `numpy>=2` typed as it stands would send output to a file called `=2`.
    """
    text = subprocess.list2cmdline([argument])
    if text.startswith('"') or plain.fullmatch(argument):
        return text
    # A backslash right before the closing quote would be read as escaping it.
    doubled = "\\" * (len(text) - len(text.rstrip("\\")))
    return f'"{text}{doubled}"'


def command_text(argv: tuple[str, ...] | list[str], platform: str) -> str:
    """One command as it could be typed: for showing only, nothing is ever run from this text."""
    if platform == "win32":
        return " ".join(_quoted_for_windows(argument) for argument in argv)
    return shlex.join(argv)


def paste_text(argv: tuple[str, ...] | list[str], platform: str) -> str | None:
    """One command as text to paste into a terminal, or None if there is no such text.

    This text is run, by whatever shell it is pasted into: sh, bash or zsh,
    and on Windows cmd.exe or PowerShell. So every argument that holds more
    than plain characters is quoted: `numpy>=2` must not send the output to a
    file called `=2`, and a directory called `a&calc` must not start calc.
    Elsewhere single quotes cover everything. On Windows the two shells read
    an argument that holds `$`, a backtick, `%` or a double quote differently
    whatever the quoting, and then no text is offered at all.
    """
    if platform != "win32":
        return shlex.join(argv)
    if any(_NEVER_ON_WINDOWS & set(argument) for argument in argv):
        return None
    return " ".join(_quoted_for_windows(argument, _PLAIN_TO_PASTE) for argument in argv)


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

    A dashboard that may not run anything offers this to copy. It may be
    typed anywhere, also inside a project, where `tt env create` would by
    default put the environment into the project and its setting into the
    project's local file. So the command says where the environment goes
    (`--in-store` or `--path`) and which settings file is written.
    """
    if request.project is not None:
        command = ["tt", "project", "new", request.project.directory]
        command += ["--name", request.project.name, "--env-name", request.name]
    else:
        command = ["tt", "env", "create", request.name]
    command += ["--tool", request.tool, "--python", request.python, "--torch", request.torch]
    if request.gpu_target:
        command += ["--gpu-target", request.gpu_target]
    if request.project is None:
        command += ["--in-store"] if request.root == "store" else ["--path", request.location]
    for package in request.packages:
        command += ["--with", package]
    if request.index_url:
        command += ["--index-url", request.index_url]
    if request.register is not None:
        command += ["--register-as", request.register.backend, f"--{request.register.layer}"]
    return command
