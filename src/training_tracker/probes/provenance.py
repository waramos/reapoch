"""What produced a run: code, command, environment. See ARCHITECTURE.md §10."""

from __future__ import annotations

import getpass
import json
import os
import re
import socket
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from .. import settings
from .._util import run_git, sha256_file, sha256_text
from ..store.shareable import _PATH_ENV_VARS as _ENV_LOCAL
from ..store.shareable import _env_spec as launched_as  # noqa: F401 - used by run recorders
from ..store.shareable import shareable_name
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
# Any other recorded variable joins them when its value holds an absolute
# path: at its start, or after a separator in a list such as `a=1;D:/cache`.
_HOLDS_PATH = re.compile(r"""(?:^|[\s;,=:"'])(?:[A-Za-z]:[\\/]|[\\/]|~)""")

_MAX_PATCH_BYTES = 5 * 1024 * 1024


def _git(args: list[str], cwd: Path) -> str | None:
    result = run_git(args, cwd)
    return result.stdout.strip() if result is not None and result.returncode == 0 else None


def git_info(cwd: Path | None = None) -> tuple[dict[str, Any], str | None]:
    """Commit, dirty diff hash and untracked metadata, plus a size-limited patch.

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
    repository = Path(root)
    # Binary patches distinguish changed binary files too; never run a repo's
    # external diff or text-conversion program while collecting provenance.
    args = ["diff", "--no-ext-diff", "--no-textconv", "--binary", "--full-index"]
    diffs = (
        [run_git([*args, "HEAD"], repository)]
        if commit
        else [
            run_git([*args, "--cached"], repository),
            run_git(args, repository),
        ]
    )
    patch = None
    if all(result is not None and result.returncode == 0 for result in diffs):
        patch = "".join(result.stdout for result in diffs)
        info["patch_sha256"] = sha256_text(patch)
        if len(patch.encode("utf-8", errors="replace")) > _MAX_PATCH_BYTES:
            info["patch_omitted"] = "larger than 5 MB"
            patch = None
        elif not patch:
            patch = None
    untracked = run_git(
        ["ls-files", "--others", "--exclude-standard", "--full-name", "-z"], repository
    )
    if untracked is not None and untracked.returncode == 0:
        names = sorted(name for name in untracked.stdout.split("\0") if name)
        info["untracked_count"] = len(names)
        try:
            # A name may be private and a file may be huge: retain only the
            # digest, and inspect metadata without following symlinks.
            entries = [(name, (repository / name).lstat().st_size) for name in names]
        except OSError:
            pass
        else:
            info["untracked_sha256"] = sha256_text(json.dumps(entries, ensure_ascii=True))
    return info, patch


def capture_code(cwd: Path | None = None) -> tuple[dict[str, Any], str | None]:
    """Record code for a run, accepting a launcher's report outside a checkout."""
    code, patch = git_info(cwd)
    if not code["available"]:
        commit = os.environ.get("REAPOCH_LAUNCH_GIT_COMMIT", "")
        dirty = os.environ.get("REAPOCH_LAUNCH_GIT_DIRTY")
        if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit) and dirty in ("true", "false"):
            code = {
                "available": True,
                "commit": commit,
                "dirty": dirty == "true",
                "source": "launcher",
            }
    return code, patch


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


def pixi_lock_part(lock: Path, name: str) -> str | None:
    """Hash of what a pixi lockfile says of the environment `name`, or None if it has no
    such entry or cannot be read.

    One lockfile covers every environment of a project. An environment's entry under
    `environments:` lists its channels and the exact package files it installs for each
    platform, so it changes when that environment does and not when another is added.
    The entry is taken as text, by its indentation: the standard library reads no YAML,
    and pixi writes the file in one layout.
    """
    try:
        lines = lock.read_text(encoding="utf-8").splitlines()
        start = lines.index("environments:")
    except (OSError, ValueError):
        return None
    part: list[str] | None = None
    for line in lines[start + 1 :]:
        if line and not line.startswith(" "):
            break  # the next top-level key
        if line.startswith("  ") and not line.startswith("   "):
            if part is not None:
                break  # the next environment
            if line.strip() in (f"{name}:", f"'{name}':", f'"{name}":'):
                part = []
        elif part is not None:
            part.append(line.rstrip())
    return sha256_text("\n".join(part)) if part else None


def environment_info() -> dict[str, Any]:
    """Which environment this interpreter belongs to, and a hash that pins it."""
    # Each `dist.metadata` reads and parses the file again, and `dist.version` is one more.
    found = (dist.metadata for dist in metadata.distributions())
    packages = sorted(
        {f"{meta['Name']}=={meta['Version']}" for meta in found if meta["Name"]}, key=str.lower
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
        # The file's own hash, and so the fingerprint, changes when any environment of the
        # project does. This one is of the environment the run used, and is what two runs
        # are compared by.
        info["lock_environment_sha256"] = pixi_lock_part(lock, pixi_env)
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
    return shareable_name(value) if isinstance(value, str) and value.strip("/\\") else None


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


def capture(
    cwd: Path | None = None, *, effective: settings.Settings | None = None
) -> tuple[dict[str, Any], str | None]:
    """Full provenance snapshot and the dirty patch, if any."""
    effective = effective or settings.load(cwd)
    capture_settings = effective.section("capture")
    code, patch = capture_code(cwd)
    git_root = code.pop("root", None)
    provenance = {
        "code": code,
        "command": command_info(git_root),
        "environment": environment_info(),
        "hardware": system_info(),
        "datasets": {},
        "seed": None,
        "backend": None,
    }
    if not capture_settings["packages"]:
        provenance["environment"].pop("packages", None)
    # Imported on use: the SDK package imports this module while it loads.
    from ..sdk.config import redact

    if capture_settings["env_vars"]:
        # A recorded variable can itself hold a credential (TT_API_KEY, say).
        provenance["env_vars"] = redact(allowed_env())
    if capture_settings["host_details"]:
        local = local_info(git_root)
        if not capture_settings["env_vars"]:
            local.pop("env", None)
        else:
            local["env"] = redact(local.get("env") or {})
        local["settings_files"] = {
            layer.name: str(layer.path.absolute()) for layer in effective.layers if layer.exists
        }
        provenance["local"] = local
    else:
        from ..store.shareable import shareable_argv

        provenance["command"]["argv"] = shareable_argv(provenance["command"]["argv"])
    run_settings = effective.section("run")
    # The portable record identifies the file without recording its machine path.
    run_settings["config"] = bare_name(run_settings["config"]) or ""
    provenance["settings"] = {
        "capture": capture_settings,
        "checkpoints": effective.section("checkpoints"),
        "run": run_settings,
        "layers": effective.layer_names(),
    }
    if not capture_settings["git_patch"]:
        patch = None
    return provenance, patch
