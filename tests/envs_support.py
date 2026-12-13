"""Helpers for the tests of environment creation. Not a test module itself.

Nothing here looks at the machine the tests run on: tools are described by
hand, or faked with a small Python script that a test puts on a `PATH` it
builds itself.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

from training_tracker.envs import Machine, Request, Tool

CREATED = 1731580000.0

# Tools as they might be found on each platform. The paths are made up.
POSIX_TOOLS = {
    "uv": Tool("uv", "/opt/bin/uv", "0.13.6"),
    "pixi": Tool("pixi", "/opt/bin/pixi", "0.76.2"),
    "venv": Tool("venv", "/usr/bin/python3.12", "3.12.7"),
    "conda": Tool("conda", "/opt/conda/bin/conda", "25.9.1"),
    "mamba": Tool("mamba", "/opt/conda/bin/mamba", "2.3.2"),
}
WINDOWS_TOOLS = {
    "uv": Tool("uv", "C:\\tools\\uv.exe", "0.13.6"),
    "pixi": Tool("pixi", "C:\\tools\\pixi.exe", "0.76.2"),
    "venv": Tool("venv", "C:\\Python312\\python.exe", "3.12.7"),
    "conda": Tool("conda", "C:\\conda\\Scripts\\conda.exe", "25.9.1"),
    "mamba": Tool("mamba", "C:\\conda\\Scripts\\mamba.exe", "2.3.2"),
}
LOCATIONS = {
    "linux": "/home/you/envs/demo",
    "darwin": "/Users/you/envs/demo",
    "win32": "D:\\ml\\envs\\demo",
}
REGISTRIES = {
    "linux": "/home/you/.config/training-tracker/envs.json",
    "darwin": "/Users/you/Library/Application Support/training-tracker/envs.json",
    "win32": "C:\\Users\\you\\AppData\\Roaming\\training-tracker\\envs.json",
}


def tools_for(platform: str) -> dict[str, Tool]:
    return dict(WINDOWS_TOOLS if platform == "win32" else POSIX_TOOLS)


def make_request(tool: str, torch: str = "none", platform: str = "linux", **changes) -> Request:
    """A validated request written out by hand, for the tests of `plan`."""
    fields = {
        "name": "demo",
        "tool": tool,
        "python": "3.12",
        "torch": torch,
        "packages": (),
        "location": LOCATIONS[platform],
        "platform": platform,
        "created": CREATED,
        "registry": REGISTRIES[platform],
    }
    fields.update(changes)
    return Request(**fields)


def commands(steps) -> list[list[str]]:
    """The argument lists of a plan's `run` steps, in order."""
    return [list(step.argv) for step in steps if step.kind == "run"]


def host_platform() -> str:
    return "linux" if sys.platform.startswith("linux") else sys.platform


def make_machine(tmp_path: Path, tools: dict[str, Tool] | None = None, **changes) -> Machine:
    """A machine whose store, config directory and working directory are under `tmp_path`.

    The tools are the real interpreter for venv and nothing else, unless given.
    The config directory is the one the `isolated_settings` fixture set up, so
    that what validation reads and what the runner writes are the same files.
    """
    fields = {
        "platform": host_platform(),
        "tools": tools or {"venv": Tool("venv", sys.executable, _own_version())},
        "store": tmp_path / "store",
        "config_dir": Path(os.environ["TT_CONFIG_DIR"]),
        "cwd": tmp_path,
    }
    fields.update(changes)
    return Machine(**fields)


def _own_version() -> str:
    return ".".join(str(part) for part in sys.version_info[:3])


def own_python() -> str:
    """The version of the interpreter running the tests, as `3.14`."""
    return ".".join(str(part) for part in sys.version_info[:2])


# The start of every fake tool: note the arguments it was called with, and
# answer `--version`.
_FAKE_HEAD = """\
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ARGS = sys.argv[1:]
with open(os.path.join(HERE, "calls.jsonl"), "a", encoding="utf-8") as handle:
    handle.write(json.dumps(ARGS) + "\\n")
if ARGS == ["--version"]:
    print({banner!r})
    sys.exit(0)
"""

# A fake git that has nothing committed: asked whether it tracks a file, it says no, as git
# does, with exit code 1. A fake that agreed to everything would call every file committed
# whenever the test's temporary directory lies inside a repository.
FAKE_GIT = """\
if "ls-files" in ARGS:
    sys.stderr.write("error: pathspec did not match any file(s) known to git\\n")
    sys.exit(1)
"""

# A fake uv: `uv venv DIR` leaves a directory that looks like a virtual
# environment, `uv pip install` only says that it installed something. The
# exit code of an install can be set from outside, to try a failure.
FAKE_UV = """\
if ARGS[:1] == ["venv"]:
    inside = os.path.join(ARGS[1], "Scripts" if os.name == "nt" else "bin")
    os.makedirs(inside)
    open(os.path.join(inside, "python.exe" if os.name == "nt" else "python"), "w").close()
    open(os.path.join(ARGS[1], "pyvenv.cfg"), "w").close()
    print("Creating virtual environment at: " + ARGS[1])
elif ARGS[:2] == ["pip", "install"]:
    print("Resolved 2 packages")
    print("Installed 2 packages", file=sys.stderr)
    sys.exit(int(os.environ.get("FAKE_INSTALL_EXIT", "0")))
"""


def write_fake_tool(directory: Path, name: str, body: str = "", banner: str | None = None) -> Path:
    """Put a fake tool called `name` into `directory` and return the program's path.

    The tool is a Python script. What makes it a program that can be found on
    `PATH` is a two-line wrapper: a `.cmd` file on Windows, a shell script
    elsewhere. Each call appends its arguments to `calls.jsonl` beside it.
    `banner` is what it prints for `--version`.
    """
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / f"{name}_fake.py"
    head = _FAKE_HEAD.format(banner=f"{name} 1.2.3" if banner is None else banner)
    script.write_text(head + body, encoding="utf-8")
    if sys.platform == "win32":
        program = directory / f"{name}.cmd"
        program.write_text(f'@"{sys.executable}" "{script}" %*\n', encoding="utf-8")
    else:
        program = directory / name
        program.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8"
        )
        program.chmod(program.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return program


# A fake `venv` module, for the tests of jobs: creating a real environment
# takes many seconds. What it does is chosen through environment variables:
# say some lines, print a number of lines, wait with a child process of its
# own (their process ids go into a file), end with an exit code.
FAKE_VENV = """\
import os, subprocess, sys, time
target = sys.argv[1]
os.makedirs(target)
print("creating the environment in " + target)
for line in os.environ.get("FAKE_VENV_SAYS", "").split("|"):
    if line:
        print(line)
for number in range(int(os.environ.get("FAKE_VENV_LINES", "0"))):
    print("line %d" % number)
seconds = float(os.environ.get("FAKE_VENV_SLEEP", "0"))
if seconds:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(%r)" % seconds])
    with open(os.environ["FAKE_VENV_PIDS"], "w") as handle:
        handle.write("%d %d" % (os.getpid(), child.pid))
    time.sleep(seconds)
sys.exit(int(os.environ.get("FAKE_VENV_EXIT", "0")))
"""


def use_fake_venv(monkeypatch, directory: Path) -> Path:
    """Make `python -m venv DIR` run `FAKE_VENV` in the processes this test starts.

    The fake is a module called `venv` in a directory the test puts on
    `PYTHONPATH`, which Python searches before its own library. The program
    that runs is the real interpreter, so no wrapper stands in between: the
    same on every platform, and on Windows nothing goes through cmd.exe.
    Returns the file the fake writes its process ids to.
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "venv.py").write_text(FAKE_VENV, encoding="utf-8")
    earlier = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(directory), earlier])))
    pids = directory / "pids.txt"
    monkeypatch.setenv("FAKE_VENV_PIDS", str(pids))
    return pids


def calls(directory: Path) -> list[list[str]]:
    """The argument lists the fake tools in `directory` were called with, in order."""
    path = directory / "calls.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def link(target: Path, name: Path) -> None:
    """A directory link that needs no special rights: a junction on Windows, a symlink elsewhere."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(name))
    else:
        os.symlink(target, name, target_is_directory=True)
