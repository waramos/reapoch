"""Environments a training command can run in. See ARCHITECTURE.md §8.

Each compute backend needs its own torch build, and two torch builds cannot
share an environment. So choosing a backend means choosing an environment,
and the launcher supports three kinds so that it does not depend on pixi:

    pixi     a named environment of a pixi project
    venv     a virtual environment directory
    python   an explicit interpreter
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..paths import load_machine_config, machine_config_path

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
    """Parse `-e`: `NAME`, `pixi:NAME[@MANIFEST]`, `venv:PATH` or `python:PATH`."""
    if text.startswith("venv:"):
        return EnvSpec("venv", path=_abs(text[5:], Path.cwd()))
    if text.startswith("python:"):
        return EnvSpec("python", path=_abs(text[7:], Path.cwd()))
    if text.startswith("pixi:"):
        text = text[5:]
    name, _, manifest = text.partition("@")
    return EnvSpec("pixi", name=name, manifest=_abs(manifest, Path.cwd()) if manifest else None)


def for_backend(backend: str) -> EnvSpec | None:
    """The environment the machine config maps this backend to, if any."""
    entries = (load_machine_config().get("backends") or {}).get("environments") or {}
    if backend not in entries:
        return None
    return from_config(entries[backend], machine_config_path().parent)


def configured_backends() -> dict[str, EnvSpec]:
    entries = (load_machine_config().get("backends") or {}).get("environments") or {}
    base = machine_config_path().parent
    return {name: from_config(value, base) for name, value in entries.items()}


def venv_python(venv: str) -> Path:
    root = Path(venv)
    if sys.platform == "win32":
        return root / "Scripts" / "python.exe"
    return root / "bin" / "python"


def _clean_env(env: dict[str, str]) -> dict[str, str]:
    """Drop the launcher's own environment markers and its PATH entries."""
    prefix = os.path.normcase(os.path.abspath(sys.prefix))
    cleaned = {
        k: v
        for k, v in env.items()
        if not k.upper().startswith(_STRIP_PREFIXES)
        and k.upper() not in _STRIP_EXACT
        # Anything else pointing into the launcher's environment, such as
        # SSL_CERT_DIR, is wrong for the target environment too.
        and not (k.upper() != "PATH" and os.path.normcase(v).startswith(prefix))
    }
    path_key = next((k for k in cleaned if k.upper() == "PATH"), "PATH")
    kept = []
    for entry in cleaned.get(path_key, "").split(os.pathsep):
        if not entry:
            continue
        if os.path.normcase(os.path.abspath(entry)).startswith(prefix):
            continue  # the launcher's environment must not shadow the target's
        kept.append(entry)
    cleaned[path_key] = os.pathsep.join(kept)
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
    is_python = Path(command[0]).name.lower() in _PYTHON_NAMES

    if spec.kind == "pixi":
        prefix = ["pixi", "run", "-e", spec.name]
        if spec.manifest:
            prefix += ["--manifest-path", spec.manifest]
        return prefix + list(command), env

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
