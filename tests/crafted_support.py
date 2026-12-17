"""Runs made of crafted files, for the tests of every command that reads an imported run.

A bundle someone sent can hold any JSON. `two_runs` puts this machine's own run and one
imported from such a bundle into a store, so a test can check that a command reads what it
can of the crafted run and still shows the other.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from training_tracker._util import atomic_write_json
from training_tracker.paths import runs_dir
from training_tracker.store.bundle import import_run

GOOD = "20260102-000000-good"
CRAFTED = "20260101-000000-bad0"

# Nested far past the readers' limit of 100 levels, and past what the JSON parser can take
# where its stack is small: see `small_parser_stack`.
DEEP = "[" * 100_000 + "]" * 100_000

# A whole number too large for a float: JSON holds it, and `float()` of it raises.
HUGE = 10**400


def lines(*records: Any) -> str:
    """A JSON lines file of these records; a record given as text is written as it is."""
    return "".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in records)


def small_parser_stack(monkeypatch: Any) -> None:
    """Make `json.loads` refuse DEEP, as it does where the C stack is small.

    How deep Python 3.14's parser gets depends on the stack the platform gives it: DEEP
    raises RecursionError on Windows and on most desktops, and parses on CI's Linux runner.
    """
    real = json.loads

    def loads(raw: Any, *args: Any, **kwargs: Any) -> Any:
        if raw.count(b"[" if isinstance(raw, (bytes, bytearray)) else "[") >= 100_000:
            raise RecursionError("maximum recursion depth exceeded while decoding a JSON array")
        return real(raw, *args, **kwargs)

    monkeypatch.setattr(json, "loads", loads)


def bundle(path: Path, files: dict[str, Any]) -> Path:
    """A bundle of one run, `CRAFTED`, whose files are `files` (run.json is merged in)."""
    meta = {"id": CRAFTED, "name": "crafted", "project": "survey", "created": 1.0}
    meta.update(files.get("run.json", {}))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("run/run.json", json.dumps(meta))
        for name, content in files.items():
            if name != "run.json":
                text = content if isinstance(content, str) else json.dumps(content)
                archive.writestr(f"run/{name}", text)
    return path


def two_runs(store: Path, tmp_path: Path, files: dict[str, Any]) -> None:
    """This machine's run, and one imported from a bundle that holds `files`."""
    root = runs_dir(store) / GOOD
    atomic_write_json(
        root / "run.json", {"id": GOOD, "name": "good", "project": "survey", "created": 2.0}
    )
    atomic_write_json(
        root / "status.json", {"state": "finished", "started_at": 10.0, "ended_at": 70.0}
    )
    import_run(bundle(tmp_path / "crafted.zip", files), store)
