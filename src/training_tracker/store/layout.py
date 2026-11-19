"""Names of the files inside a run directory. See ARCHITECTURE.md §6."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .._util import private_mkdir
from ..paths import ensure_store, tt_home

SCHEMA_VERSION = 1
LAUNCH_LOCK_NAME = "launch.lock"


def launch_lock_path(home: Path | None = None) -> Path:
    """Path of the machine-wide non-CPU launch lock in the store."""
    return (home or tt_home()) / LAUNCH_LOCK_NAME


# Run states written to status.json. "stale" is derived by readers, never written.
STATES = ("created", "running", "finished", "failed", "stopped")
TERMINAL_STATES = ("finished", "failed", "stopped")

# What `new_run_id()` produces, optionally followed by a numeric suffix.
_RUN_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-z]{4}(-[0-9]+)?")


def valid_run_id(value: Any) -> bool:
    """True for a string shaped like a run id: `YYYYMMDD-HHMMSS-xxxx`, optionally `-N`.

    A run id becomes a directory name, so an id that arrives from outside (a
    bundle, a URL) is checked against this before it is joined to a path.
    """
    return isinstance(value, str) and _RUN_ID.fullmatch(value) is not None


class RunPaths:
    """Every path inside one run directory."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @property
    def run_id(self) -> str:
        return self.root.name

    # written once
    @property
    def run_json(self) -> Path:
        return self.root / "run.json"

    @property
    def launch_json(self) -> Path:
        return self.root / "launch.json"

    @property
    def config_json(self) -> Path:
        return self.root / "config.json"

    @property
    def provenance_json(self) -> Path:
        return self.root / "provenance.json"

    @property
    def grid_json(self) -> Path:
        return self.root / "grid.json"

    # rewritten on state change only
    @property
    def status_json(self) -> Path:
        return self.root / "status.json"

    # optional; rewritten atomically on declaration change
    @property
    def declarations_json(self) -> Path:
        return self.root / "declarations.json"

    # append-only
    @property
    def metrics_dir(self) -> Path:
        return self.root / "metrics"

    @property
    def scalars(self) -> Path:
        return self.metrics_dir / "scalars.jsonl"

    @property
    def system(self) -> Path:
        return self.metrics_dir / "system.jsonl"

    @property
    def timing(self) -> Path:
        return self.metrics_dir / "timing.jsonl"

    @property
    def events(self) -> Path:
        return self.root / "events.jsonl"

    @property
    def annotations(self) -> Path:
        return self.root / "annotations.jsonl"

    @property
    def lineage(self) -> Path:
        return self.root / "lineage.jsonl"

    @property
    def stdout(self) -> Path:
        return self.root / "stdout.log"

    @property
    def stderr(self) -> Path:
        return self.root / "stderr.log"

    # managed directories
    @property
    def checkpoints_dir(self) -> Path:
        return self.root / "checkpoints"

    @property
    def checkpoint_manifest(self) -> Path:
        return self.checkpoints_dir / "manifest.jsonl"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def artifact_manifest(self) -> Path:
        return self.artifacts_dir / "manifest.jsonl"

    @property
    def notes(self) -> Path:
        return self.root / "notes.md"

    @property
    def control_dir(self) -> Path:
        return self.root / "control"

    @property
    def stop_file(self) -> Path:
        return self.control_dir / "stop"

    def ensure(self) -> None:
        """Create the run directory, and the store above it if this is the first run.

        On POSIX every directory created here is readable by its owner only.
        """
        if self.root.parent.name == "runs":
            ensure_store(self.root.parent.parent)
        for directory in (
            self.root,
            self.metrics_dir,
            self.checkpoints_dir,
            self.artifacts_dir,
            self.control_dir,
        ):
            private_mkdir(directory)
