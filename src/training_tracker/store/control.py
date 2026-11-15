"""The stop-file protocol shared by writers and readers. Standard library only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from .._util import atomic_write_json, private_mkdir

StopKind = Literal["step", "epoch"]


def read_stop(path: Path) -> StopKind | None:
    """Read a request, preserving empty legacy files and failing safe on bad content."""
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError):
        return "step"
    if not content.strip():
        return "step"
    try:
        data = json.loads(content)
    except ValueError:
        return "step"
    return "epoch" if isinstance(data, dict) and data.get("kind") == "epoch" else "step"


def request_stop(path: Path, kind: StopKind = "step") -> None:
    """Replace a request atomically so readers cannot mistake a partial write for step."""
    if kind not in ("step", "epoch"):
        raise ValueError("stop kind must be step or epoch")
    private_mkdir(path.parent)
    atomic_write_json(path, {"kind": kind})


def cancel_stop(path: Path) -> bool:
    """Withdraw a request, returning whether there was a control file to remove."""
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True
