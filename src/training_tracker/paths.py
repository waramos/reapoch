"""Where things live on this machine. Standard library only."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from ._util import warn


def tt_home() -> Path:
    """Root of the local store: `$TT_HOME`, or `~/.training-tracker`."""
    value = os.environ.get("TT_HOME")
    return Path(value).expanduser() if value else Path.home() / ".training-tracker"


def runs_dir(home: Path | None = None) -> Path:
    return (home or tt_home()) / "runs"


def index_path(home: Path | None = None) -> Path:
    return (home or tt_home()) / "index.sqlite"


def cache_dir(home: Path | None = None) -> Path:
    return (home or tt_home()) / "cache"


def capabilities_dir(home: Path | None = None) -> Path:
    return (home or tt_home()) / "capabilities"


def queue_dir(home: Path | None = None) -> Path:
    return (home or tt_home()) / "queue"


def models_dir(home: Path | None = None) -> Path:
    return (home or tt_home()) / "models"


def trash_dir(home: Path | None = None) -> Path:
    return (home or tt_home()) / "trash"


def machine_config_path(home: Path | None = None) -> Path:
    return (home or tt_home()) / "config.toml"


def load_machine_config(home: Path | None = None) -> dict[str, Any]:
    """Machine-level settings: backend preference and environments, dataset aliases.

    A missing file is normal. A file that fails to parse is reported and ignored,
    because a typo in a settings file must not stop a training run.
    """
    path = machine_config_path(home)
    if not path.is_file():
        return {}
    try:
        # utf-8-sig: Windows editors and PowerShell often write a byte-order
        # mark, which the TOML parser rejects.
        return tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        warn(f"ignoring {path}: {exc}")
        return {}
