"""What a request, a step and a machine are. Standard library only."""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..backends import DEFAULT_ORDER

# The tools an environment can be created with, in the order they are offered.
TOOLS = ("uv", "pixi", "venv", "conda", "mamba")
# The backend names the dashboard may register an environment for.
BACKENDS = tuple(DEFAULT_ORDER)
# The Python versions offered by default: the ones the tracker itself is tested on.
PYTHON_VERSIONS = ("3.11", "3.12", "3.13", "3.14")
DEFAULT_PYTHON = "3.12"
# The tracker's SDK needs at least this, so an older environment cannot import it.
OLDEST_TRACKER_PYTHON = (3, 11)
MAX_PACKAGES = 40
# How long a job started from the dashboard may run, in seconds.
TIMEOUT_S = 1800

# The file inside a created environment that says the tracker made it.
MARKER_FILE = ".tt-env.json"
# The file in the config directory that lists the environments the tracker made.
REGISTRY_FILE = "envs.json"


@dataclass(frozen=True)
class Step:
    """One thing a plan does. Nothing happens that is not a step.

    `text` is the whole file for an ordinary `write`. Two files are shared with
    other entries, so there it holds only what is added: one entry as JSON for
    the registry (`envs.json`), one `key = value` line of TOML for a settings
    file (`config.toml` or `tt.local.toml`).
    """

    kind: str  # "run", "write" or "mkdir"
    label: str  # one short sentence for people
    # kind "run": the exact argument list; argv[0] is an absolute path to the
    # tool or interpreter.
    argv: tuple[str, ...] = ()
    # kind "run": the directory the command starts in. None, which is what
    # `plan` gives every command, is an empty directory the runner makes.
    cwd: str | None = None
    path: str | None = None  # kind "write"/"mkdir": the file or directory
    text: str | None = None  # kind "write": see above


@dataclass(frozen=True)
class Tool:
    """One of the tools, as found on this machine."""

    name: str
    path: str | None  # absolute path of the program; None if it was not found
    version: str | None  # None if it was not found or would not say
    site: str = ""

    @property
    def available(self) -> bool:
        return self.path is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "available": self.available,
            "version": self.version,
            "site": self.site,
        }


@dataclass(frozen=True)
class Project:
    """A project directory to scaffold."""

    name: str
    directory: str  # absolute
    git: str | None = None  # absolute path of git when a repository is to be started
    # Files that are already in the directory and are left as they are.
    skip: tuple[str, ...] = ()


@dataclass(frozen=True)
class Registration:
    """Use the environment for a backend: one machine setting to write."""

    backend: str
    layer: str  # "global" or "local"
    file: str  # the settings file that will change


@dataclass(frozen=True)
class Request:
    """A request that passed validation. Every path in it is absolute."""

    name: str
    tool: str
    python: str  # "3.12"
    torch: str  # a preset name; "none" for no PyTorch
    packages: tuple[str, ...]
    # The environment's directory. For pixi, the directory that holds pixi.toml.
    location: str
    platform: str  # "win32", "linux" or "darwin": decides paths and the preset's packages
    created: float
    registry: str  # the registry file the environment is recorded in
    index_url: str | None = None  # command line only: used in place of the preset's index
    interpreter: str | None = None  # venv: the Python that creates the environment
    has_manifest: bool = False  # pixi: a pixi.toml is already there, so none is created
    # pixi: that manifest is installed as it is. No Python version was asked
    # for, so the one it requires stays, and `python` is not what gets installed.
    keeps_python: bool = False
    register: Registration | None = None
    project: Project | None = None
    # The location as the dashboard gave it: a root id and a path below that root.
    root: str | None = None
    path: str = ""
    warnings: tuple[str, ...] = ()
    gpu_target: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """The request in the shape the dashboard sends and gets back."""
        return {
            "name": self.name,
            "tool": self.tool,
            "python": self.python,
            "torch": self.torch,
            "gpu_target": self.gpu_target,
            "packages": list(self.packages),
            "root": self.root,
            "path": self.path,
            "register_as": self.register.backend if self.register else None,
            "project": {"name": self.project.name} if self.project else None,
        }


def _no_python(version: str) -> str | None:
    return None


def _no_gpu() -> str | None:
    return None


@dataclass(frozen=True)
class Machine:
    """What validation needs to know about this machine.

    `this_machine()` in `envs.tools` fills one in. Tests build one by hand, so
    that nothing they check depends on the computer they run on.
    """

    platform: str
    tools: Mapping[str, Tool]
    store: Path
    config_dir: Path
    # Workspace roots: the `projects.roots` setting.
    roots: tuple[Path, ...] = ()
    project_root: Path | None = None
    cwd: Path = field(default_factory=Path.cwd)
    git: str | None = None
    # Finds an interpreter of a given version ("3.12") for venv; None if there is none.
    find_python: Callable[[str], str | None] = _no_python
    # The name of this machine's GPU, for the warning about a build it cannot
    # use: "" if it has none, None if that is not known.
    find_gpu: Callable[[], str | None] = _no_gpu

    @property
    def registry(self) -> Path:
        return self.config_dir / REGISTRY_FILE


def normal_platform(platform: str | None = None) -> str:
    """`sys.platform` reduced to `win32`, `linux` or `darwin`."""
    platform = sys.platform if platform is None else platform
    return "linux" if platform.startswith("linux") else platform
