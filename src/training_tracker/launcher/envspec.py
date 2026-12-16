"""Environments a training command can run in. See ARCHITECTURE.md §8.

Each compute backend needs its own torch build, and two torch builds cannot
share an environment. So choosing a backend means choosing an environment,
and the launcher supports three kinds so that it does not depend on pixi:

    pixi     a named environment of a pixi project
    venv     a virtual environment directory
    python   an explicit interpreter
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import settings

_PYTHON_NAMES = {"python", "python3", "python.exe", "py"}
# Variables that describe the launcher's own environment and would mislead a
# child running in a different one.
_STRIP_PREFIXES = ("PIXI_", "CONDA_")
_STRIP_EXACT = ("VIRTUAL_ENV", "PYTHONHOME")


@dataclass
class EnvSpec:
    kind: str  # "current", "pixi", "venv" or "python"
    name: str | None = None  # pixi environment name
    path: str | None = None  # venv directory or interpreter path
    manifest: str | None = None  # pixi manifest

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    def label(self) -> str:
        if self.kind == "pixi":
            return f"pixi:{self.name}"
        if self.kind in ("venv", "python"):
            return f"{self.kind}:{self.path}"
        return "current"


def _abs(value: str, base: Path) -> str:
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else (base / path).resolve())


def from_config(value: Any, base: Path) -> EnvSpec:
    """Build a spec from a `[backends.environments]` entry.

    Accepts `{venv = "..."}`, `{python = "..."}`, `{pixi = "name", manifest = "..."}`
    or a bare string naming a pixi environment of the current project. Relative
    paths are resolved against the directory holding the machine config.
    """
    if isinstance(value, str):
        return EnvSpec("pixi", name=value)
    if not isinstance(value, dict):
        raise ValueError(f"cannot read environment entry {value!r}")
    if "venv" in value:
        return EnvSpec("venv", path=_abs(str(value["venv"]), base))
    if "python" in value:
        return EnvSpec("python", path=_abs(str(value["python"]), base))
    if "pixi" in value:
        manifest = value.get("manifest")
        return EnvSpec(
            "pixi",
            name=str(value["pixi"]),
            manifest=_abs(str(manifest), base) if manifest else None,
        )
    raise ValueError(f"environment entry needs 'venv', 'python' or 'pixi': {value!r}")


def from_flag(text: str) -> EnvSpec:
    """Parse `-e`: `NAME`, `pixi:NAME[@MANIFEST]`, `venv:PATH` or `python:PATH`.

    A name alone is an environment of `tt env list` when there is one of that
    name, which is what `tt env create NAME` leaves, and a pixi environment
    otherwise. `pixi:NAME` always means the pixi environment.
    """
    if text.startswith("venv:"):
        return EnvSpec("venv", path=_abs(text[5:], Path.cwd()))
    if text.startswith("python:"):
        return EnvSpec("python", path=_abs(text[7:], Path.cwd()))
    if text.startswith("pixi:"):
        text = text[5:]
    elif "@" not in text:
        from ..envs import registry  # imported here: the registry reads this module

        record = registry.read().get(text)
        if record:
            return from_config(record["entry"], Path.cwd())
    name, _, manifest = text.partition("@")
    if not name or name.startswith("-"):
        # It goes onto pixi's command line, where a leading dash would be read as an option.
        raise ValueError(f"{name!r} is not the name of an environment")
    return EnvSpec("pixi", name=name, manifest=_abs(manifest, Path.cwd()) if manifest else None)


def for_backend(backend: str) -> EnvSpec | None:
    """The environment the machine config maps this backend to, if any."""
    entries = settings.load().get("backends.environments")
    if backend not in entries:
        return None
    return from_config(entries[backend], Path.cwd())


def configured_backends() -> dict[str, EnvSpec]:
    entries = settings.load().get("backends.environments")
    base = Path.cwd()
    return {name: from_config(value, base) for name, value in entries.items()}


def venv_python(venv: str) -> Path:
    root = Path(venv)
    if sys.platform == "win32":
        return root / "Scripts" / "python.exe"
    return root / "bin" / "python"


def default_python() -> str:
    """The interpreter for a command the tool builds itself, when no environment is named.

    These commands (the smoke test, the analyses) need PyTorch. If the
    interpreter running this program has it, that is the one: `tt` was
    installed into the training environment, and it may have been started by
    its path without that environment being activated. Otherwise `tt` lives
    apart from the training environment, so the command runs where the person
    is working, as `tt run -- python train.py` would: `python` as the shell
    finds it, then `python3` (stock Ubuntu has no `python`). `build` recognises
    all of these and puts a named environment's interpreter in their place.
    """
    try:
        here = importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        here = False
    if here:
        return sys.executable
    # Imported here: `envs` reads this module. `shutil.which` would also look in the
    # working directory on Windows, which may be a project that arrived from elsewhere.
    from ..envs.tools import on_path

    return on_path("python") or on_path("python3") or sys.executable


def _clean_env(env: dict[str, str]) -> dict[str, str]:
    """Drop environment markers and paths inside the launcher's isolated environment.

    System Python paths are retained. Values containing `os.pathsep` are
    filtered entry by entry, preserving unrelated paths and empty entries.
    """
    isolated = sys.prefix != sys.base_prefix or (Path(sys.prefix) / "conda-meta").is_dir()
    prefix = os.path.normcase(os.path.abspath(sys.prefix))

    def inside(value: str) -> bool:
        if not isolated or not os.path.isabs(value):
            return False
        try:
            return os.path.commonpath([prefix, os.path.normcase(os.path.abspath(value))]) == prefix
        except ValueError:
            return False  # different drives on Windows

    cleaned = {}
    for key, value in env.items():
        if key.upper().startswith(_STRIP_PREFIXES) or key.upper() in _STRIP_EXACT:
            continue
        # Filter path lists entry by entry so unrelated library and data paths survive.
        if key.upper() == "PATH" or os.pathsep in value:
            cleaned[key] = os.pathsep.join(p for p in value.split(os.pathsep) if not inside(p))
        elif not inside(value):
            cleaned[key] = value
    return cleaned


def build(
    spec: EnvSpec, command: list[str], env: dict[str, str]
) -> tuple[list[str], dict[str, str]]:
    """Wrap `command` so it runs in `spec`. Returns the argument list and environment."""
    if not command:
        raise ValueError("no command given")
    if spec.kind == "current":
        return list(command), dict(env)

    env = _clean_env(env)
    path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
    is_python = Path(command[0]).name.lower() in _PYTHON_NAMES or command[0] == sys.executable

    if spec.kind == "pixi":
        prefix = ["pixi", "run", "-e", spec.name]
        if spec.manifest:
            prefix += ["--manifest-path", spec.manifest]
        argv = ["python", *command[1:]] if is_python else list(command)
        return prefix + argv, env

    if spec.kind == "venv":
        interpreter = venv_python(spec.path)
        if not interpreter.is_file():
            raise FileNotFoundError(f"no interpreter at {interpreter}")
        env["VIRTUAL_ENV"] = spec.path
        env[path_key] = os.pathsep.join([str(interpreter.parent), env.get(path_key, "")])
        argv = [str(interpreter), *command[1:]] if is_python else list(command)
        return argv, env

    if spec.kind == "python":
        interpreter = Path(spec.path)
        if not interpreter.is_file():
            raise FileNotFoundError(f"no interpreter at {interpreter}")
        env[path_key] = os.pathsep.join([str(interpreter.parent), env.get(path_key, "")])
        argv = [str(interpreter), *command[1:]] if is_python else list(command)
        return argv, env

    raise ValueError(f"unknown environment kind {spec.kind!r}")
