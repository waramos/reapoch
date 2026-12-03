"""Finding the tools on this machine. Standard library only.

A tool is looked for on `PATH` and asked for its version. It is never started
through a shell, and a request never names a path to one: only what is found
here is run.
"""

from __future__ import annotations

import errno
import importlib.util
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

from .. import settings
from .._util import read_json
from ..paths import cache_dir, tt_home
from .model import TOOLS, Machine, Tool, normal_platform

SITES = {
    "uv": "https://docs.astral.sh/uv/",
    "pixi": "https://pixi.sh/",
    "venv": "https://docs.python.org/3/library/venv.html",
    "conda": "https://docs.conda.io/",
    "mamba": "https://mamba.readthedocs.io/",
}
# A tool that takes longer than this to say its version is treated as silent.
VERSION_TIMEOUT_S = 10.0
_VERSION = re.compile(r"\d+(?:\.\d+)+")
# Windows hands these to cmd.exe, which reads the arguments by its own rules.
BATCH_SUFFIXES = (".bat", ".cmd")
# Characters cmd.exe gives a meaning to, wherever they stand in an argument.
_CMD_SPECIAL = set('&|<>^%!"\r\n')


def _in_directories(name: str, directories: list[str], suffixes: tuple[str, ...]) -> str | None:
    for directory in directories:
        for suffix in suffixes:
            candidate = os.path.join(directory, name + suffix)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return os.path.abspath(candidate)
    return None


def on_path(name: str, path: str | None = None) -> str | None:
    """The absolute path of a program in the directories of `PATH`, or None.

    Only those directories are searched. `shutil.which` also looks in the
    working directory on Windows, and an entry of `PATH` that is empty or
    relative means the working directory too: a program that merely lies in
    the directory `tt` was started in, which may be someone else's project,
    must never be taken for a tool.

    On Windows a real executable is preferred over a batch file anywhere on
    `PATH`. conda and mamba are often there twice, as `conda.bat` and as
    `conda.exe`, and a batch file goes through cmd.exe (see `batch_file_problem`).
    """
    directories = _path_directories(os.environ.get("PATH", "") if path is None else path)
    if sys.platform != "win32":
        return _in_directories(name, directories, ("",))
    return _in_directories(name, directories, (".exe",)) or _in_directories(
        name, directories, BATCH_SUFFIXES
    )


def child_path(env: dict[str, str]) -> str | None:
    """The `PATH` a child started with this environment will have, or None if it names none.

    An empty `PATH` is an answer, not an absence: the launcher's own directories may all
    have been taken out of it, and falling back to this process's `PATH` would put them back.
    """
    if sys.platform != "win32":
        return env.get("PATH")
    # Windows does not mind the letters' case, and `Path` is how it usually spells it.
    return next((value for key, value in env.items() if key.upper() == "PATH"), None)


def _path_directories(text: str) -> list[str]:
    """The absolute directories a `PATH` names."""
    entries = text.split(os.pathsep)
    if sys.platform == "win32":
        entries = [entry.strip('"') for entry in entries]  # quoted when it holds a space
    return [entry for entry in entries if os.path.isabs(entry)]


def resolve_command(program: str, path: str | None = None) -> str:
    """The program a command names, by its full path when `PATH` has it.

    A name with a directory in it is left alone: the person wrote where it is. A bare name
    is looked for as `on_path` does, so `python` or `pixi` lying in the working directory
    is not taken in place of the one on `PATH`. A name the absolute directories of `PATH`
    do not have is refused with FileNotFoundError. Handed on as written it could still be
    found in the working directory: Windows looks there before it gives up, and elsewhere
    an empty or relative entry of `PATH` means the same place.
    """
    if os.path.dirname(program):
        return program
    found = on_path(program, path)
    if found is None and sys.platform == "win32" and os.path.splitext(program)[1]:
        directories = _path_directories(os.environ.get("PATH", "") if path is None else path)
        found = _in_directories(program, directories, ("",))
    if found is None:
        raise FileNotFoundError(errno.ENOENT, "not found on PATH", program)
    return found


def read_version(program: str, timeout: float = VERSION_TIMEOUT_S) -> str | None:
    """What `PROGRAM --version` prints, reduced to the number. None if it does not answer."""
    try:
        result = subprocess.run(
            [program, "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = _VERSION.search(result.stdout) or _VERSION.search(result.stderr)
    return match.group(0) if match else None


class _UnavailableVenv(Tool):
    reason = (
        "ensurepip is unavailable; install the distribution's venv package "
        "(python3-venv on Debian and Ubuntu), or use uv"
    )

    def as_dict(self) -> dict:
        return {**super().as_dict(), "reason": self.reason}


def detect_tools(path: str | None = None) -> dict[str, Tool]:
    """Every tool, found or not, in the order they are offered.

    `path` is a search path in the form of the `PATH` variable; the default is
    `PATH` itself. venv needs ensurepip in the interpreter running this program.
    """
    found = {}
    for name in TOOLS:
        if name == "venv":
            try:
                ready = importlib.util.find_spec("ensurepip") is not None
            except (ImportError, ValueError):
                ready = False
            found[name] = (
                Tool(name, sys.executable, platform.python_version(), SITES[name])
                if ready
                else _UnavailableVenv(name, None, None, SITES[name])
            )
            continue
        program = on_path(name, path)
        version = read_version(program) if program else None
        found[name] = Tool(name, program, version, SITES[name])
    return found


def version_tuple(version: str | None) -> tuple[int, ...] | None:
    """`0.13.6` as `(0, 13, 6)`, for comparing. None when the version is not known."""
    match = _VERSION.search(version or "")
    return tuple(int(part) for part in match.group(0).split(".")) if match else None


def find_python(version: str, path: str | None = None) -> str | None:
    """An interpreter of the given version (`3.12`) on this machine, or None.

    Looked for as `python3.12` on `PATH`, and on Windows through the `py`
    launcher, which knows the installed versions. The interpreter is asked for
    its own path, so what comes back is a real program and not a launcher.
    """
    candidates = []
    program = on_path(f"python{version}", path)
    if program:
        candidates.append([program])
    launcher = on_path("py", path) if sys.platform == "win32" else None
    if launcher:
        candidates.append([launcher, f"-{version}"])
    # Written without quotes or percent signs: `python3.12` may be a batch file
    # (some version managers install one), and cmd.exe would act on those.
    probe = "import sys; print(sys.version_info[0], sys.version_info[1]); print(sys.executable)"
    for command in candidates:
        try:
            result = subprocess.run(
                [*command, "-c", probe],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=VERSION_TIMEOUT_S,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        lines = result.stdout.strip().splitlines()
        if result.returncode == 0 and len(lines) == 2 and lines[0] == version.replace(".", " "):
            return os.path.abspath(lines[1])
    return None


def batch_file_problem(argv: tuple[str, ...] | list[str]) -> str | None:
    """Why this command cannot be started safely, if its program is a Windows batch file.

    Windows runs a `.bat` or `.cmd` file through cmd.exe even when no shell was
    asked for, and cmd.exe reads `&`, `|`, `<`, `>`, `^`, `%`, `!` and quotes
    in the arguments as its own syntax. Nothing here may reach a shell, so such
    a command is refused instead of escaped.
    """
    if not argv or not argv[0].lower().endswith(BATCH_SUFFIXES):
        return None
    for argument in argv[1:]:
        if _CMD_SPECIAL & set(argument):
            name = Path(argv[0]).name
            return (
                f"{name} is a batch file, which Windows runs through cmd.exe, and the argument "
                f"{argument!r} holds a character cmd.exe would act on. Put the tool's .exe on "
                "PATH, or choose a path and packages without & | < > ^ % ! and quotes"
            )
    return None


def _gpu_name() -> str | None:
    """The GPU named in the hardware description the tracker keeps in its store.

    Only what is already there is read. Describing the hardware starts a
    program on Windows and writes into the store, and a request that is only
    being checked, for a dry run or a preview, must do neither. Returns the
    empty string if the description names no GPU, and None if the machine has
    not been described yet (`tt doctor`, `tt run` and `tt serve` all do it).
    """
    described = read_json(cache_dir() / "hardware.json")
    if not isinstance(described, dict):
        return None
    return str(described.get("gpu") or "")


def this_machine(tools: dict[str, Tool] | None = None) -> Machine:
    """This machine as the settings in effect describe it.

    The dashboard passes the tools it found when it started, so that a request
    can never make it look for a program again.
    """
    effective = settings.load()
    return Machine(
        platform=normal_platform(),
        tools=detect_tools() if tools is None else tools,
        store=Path(os.path.abspath(tt_home())),
        config_dir=Path(os.path.abspath(settings.config_dir())),
        roots=tuple(Path(root) for root in effective.get("projects.roots") or []),
        project_root=effective.project_root,
        cwd=Path.cwd(),
        git=on_path("git", None),
        find_python=find_python,
        find_gpu=_gpu_name,
    )
