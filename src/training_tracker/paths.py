"""Where things live on this machine. Standard library only."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from . import settings
from ._util import private_mkdir


def tt_home() -> Path:
    """Root of the local store, with an environment fast path for launched runs."""
    value = os.environ.get("TT_HOME")
    return Path(value).expanduser() if value else settings.load().store()


def ensure_store(home: Path | None = None) -> Path:
    """Create a private store and keep its contents out of version control."""
    root = Path(home) if home is not None else tt_home()
    private_mkdir(root)
    ignore = root / ".gitignore"
    if not ignore.exists() or ignore.read_text(encoding="utf-8") != "*\n":
        ignore.write_text("*\n", encoding="utf-8")
    return root


def runs_dir(home: Path | None = None) -> Path:
    return (home or tt_home()) / "runs"


def index_path(home: Path | None = None) -> Path:
    return (home or tt_home()) / "index.sqlite"


def cache_dir(home: Path | None = None) -> Path:
    return (home or tt_home()) / "cache"


def prices_dir(home: Path | None = None) -> Path:
    """The optional daily electricity price cache."""
    return cache_dir(home) / "prices"


def capabilities_dir(home: Path | None = None) -> Path:
    return (home or tt_home()) / "capabilities"


def queue_dir(home: Path | None = None) -> Path:
    return (home or tt_home()) / "queue"


def sweeps_dir(home: Path | None = None) -> Path:
    """The records of searches that train their candidates in stages, and of seed noise."""
    return (home or tt_home()) / "sweeps"


def models_dir(home: Path | None = None) -> Path:
    return (home or tt_home()) / "models"


def trash_dir(home: Path | None = None) -> Path:
    return (home or tt_home()) / "trash"


def staging_dir(home: Path | None = None) -> Path:
    """Where a bundle is unpacked before it becomes a run.

    It is not under `runs/`: any directory there that holds a `launch.json`
    is listed as a run, and a half-unpacked bundle must never be one.
    """
    return (home or tt_home()) / "staging"


def load_machine_config(home: Path | None = None) -> dict[str, Any]:
    """Effective backend and dataset settings. The legacy store file is never read."""
    effective = settings.load()
    return {"backends": effective.section("backends"), "datasets": effective.section("datasets")}


def grid_dir(home: Path | None = None) -> Path:
    """The optional daily generation mix cache."""
    return cache_dir(home) / "grid"
