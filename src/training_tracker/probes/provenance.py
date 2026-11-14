"""What produced a run: code, command, environment. See ARCHITECTURE.md §10."""

from __future__ import annotations

import getpass
import os
import re
import socket
import subprocess
import sys
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

from .._util import sha256_file, sha256_text
from .hardware import system_info

# Only these environment variables are ever recorded.
_ENV_ALLOW_EXACT = (
    "PIXI_ENVIRONMENT_NAME",
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "VIRTUAL_ENV",
)
_ENV_ALLOW_PREFIX = ("PYTORCH_", "TT_")
# Of those, the ones whose value is a directory on this machine. They are
# recorded in the `local` block, never in `env_vars`.
_ENV_LOCAL = ("VIRTUAL_ENV", "TT_HOME", "TT_RUN_DIR")
# Any other recorded variable joins them when its value holds an absolute
# path: at its start, or after a separator in a list such as `a=1;D:/cache`.
_HOLDS_PATH = re.compile(r"""(?:^|[\s;,=:"'])(?:[A-Za-z]:[\\/]|[\\/]|~)""")

_MAX_PATCH_BYTES = 5 * 1024 * 1024


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=20, errors="replace"
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def git_info(cwd: Path | None = None) -> tuple[dict[str, Any], str | None]:
    """Commit, branch and dirty state, plus the uncommitted diff if there is one.

    Returns `({"available": False}, None)` outside a git repository.
    """
    cwd = Path(cwd or Path.cwd())
    root = _git(["rev-parse", "--show-toplevel"], cwd)
    if root is None:
        return {"available": False}, None
    commit = _git(["rev-parse", "HEAD"], cwd)  # None before the first commit
    status = _git(["status", "--porcelain"], cwd) or ""
    info: dict[str, Any] = {
        "available": True,
        "commit": commit,
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd) if commit else None,
        "dirty": bool(status),
        "changed_files": len(status.splitlines()),
        "root": root,
    }
    patch = None
    if status and commit:
        patch = _git(["diff", "HEAD"], cwd)
        if patch and len(patch.encode("utf-8", errors="replace")) > _MAX_PATCH_BYTES:
            info["patch_omitted"] = "larger than 5 MB"
            patch = None
    return info, patch


def command_info(git_root: str | None = None) -> dict[str, Any]:
    """The command line of this process, with credential values replaced.

    A token or password given as an argument is redacted here, at the one
    place the command line is read, so no caller can record it by accident.
    """
    # Imported on use: the SDK package imports this module while it loads.
    from ..sdk.config import redact_argv

    argv = redact_argv(list(sys.argv))
    cwd = Path.cwd()
    rel_cwd = None
    if git_root:
        try:
            rel_cwd = cwd.resolve().relative_to(Path(git_root).resolve()).as_posix()
        except ValueError:
            rel_cwd = None
    return {
        "argv": argv,
        "entry": Path(argv[0]).name if argv and argv[0] else None,
        "cwd_in_repo": rel_cwd,
    }


def environment_info() -> dict[str, Any]:
    """Which environment this interpreter belongs to, and a hash that pins it."""
    packages = sorted(
        {
            f"{dist.metadata['Name']}=={dist.version}"
            for dist in metadata.distributions()
            if dist.metadata["Name"]
        },
        key=str.lower,
    )
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "packages": packages,
        "freeze_sha256": sha256_text("\n".join(packages)),
    }
    pixi_env = os.environ.get("PIXI_ENVIRONMENT_NAME")
    manifest = os.environ.get("PIXI_PROJECT_MANIFEST")
    if pixi_env and manifest and Path(sys.prefix).parent.name == "envs":
        info["kind"] = "pixi"
        info["name"] = pixi_env
        lock = Path(manifest).parent / "pixi.lock"
        info["lock_sha256"] = sha256_file(lock) if lock.is_file() else None
        info["fingerprint"] = sha256_text(f"pixi|{pixi_env}|{info['lock_sha256']}")[:12]
    else:
        info["kind"] = "venv" if sys.prefix != sys.base_prefix else "python"
        info["name"] = Path(sys.prefix).name
        info["fingerprint"] = sha256_text(f"{info['kind']}|{info['freeze_sha256']}")[:12]
    return info


def _recorded_env() -> tuple[dict[str, str], dict[str, str]]:
    """The allowed environment variables: those fit to share, and those that name a local path."""
    shareable: dict[str, str] = {}
    local: dict[str, str] = {}
    for key, value in sorted(os.environ.items()):
        if key in _ENV_ALLOW_EXACT or key.startswith(_ENV_ALLOW_PREFIX):
            is_local = key in _ENV_LOCAL or _HOLDS_PATH.search(value)
            (local if is_local else shareable)[key] = value
    return shareable, local


def allowed_env() -> dict[str, str]:
    """What `env_vars` records: allowed variables whose value is not a local path."""
    return _recorded_env()[0]


def local_env() -> dict[str, str]:
    """Allowed variables that name a directory on this machine, such as `TT_HOME`."""
    return _recorded_env()[1]


def bare_name(value: Any) -> str | None:
    """The last component of a name or path, written with either kind of slash."""
    parts = [part for part in re.split(r"[\\/]+", value) if part] if isinstance(value, str) else []
    return parts[-1] if parts else None


def launched_as(spec: Any) -> dict[str, Any]:
    """What `environment.launched_as` records of the launcher's environment choice.

    Only the kind (`pixi`, `venv`, `python`) and, for a pixi environment, its
    name. The venv directory, interpreter or pixi manifest behind it is an
    absolute path, and belongs in the `local` block.
    """
    described: dict[str, Any] = {}
    if isinstance(spec, Mapping):
        if spec.get("kind") is not None:
            described["kind"] = spec["kind"]
        name = bare_name(spec.get("name"))
        if name:
            described["name"] = name
    return described


def local_info(git_root: str | None = None) -> dict[str, Any]:
    """Machine-identifying details. Kept in one block so exports can strip it.

    `env` holds the recorded environment variables whose value is a local
    path. Callers add `launched_as`: the environment the launcher chose, with
    its directory, interpreter or manifest. Paths the user typed, on the
    command line or in the config, are not moved here; they stay where they
    were given, and an export cuts them down.
    """
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001
        user = None
    return {
        "host": socket.gethostname(),
        "user": user,
        "cwd": str(Path.cwd()),
        "git_root": git_root,
        "interpreter": sys.executable,
        "prefix": sys.prefix,
        "env": local_env(),
    }


def capture(cwd: Path | None = None) -> tuple[dict[str, Any], str | None]:
    """Full provenance snapshot and the dirty patch, if any."""
    code, patch = git_info(cwd)
    git_root = code.pop("root", None)
    provenance = {
        "code": code,
        "command": command_info(git_root),
        "environment": environment_info(),
        "hardware": system_info(),
        "env_vars": allowed_env(),
        "datasets": {},
        "seed": None,
        "backend": None,
        "local": local_info(git_root),
    }
    return provenance, patch
