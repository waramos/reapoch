"""Validation of a run directory against the format in ARCHITECTURE.md §6."""

from __future__ import annotations

import json
from pathlib import Path

from .._util import read_json
from .layout import SCHEMA_VERSION, STATES, RunPaths

_RUN_REQUIRED = ("schema_version", "id", "name", "project", "created")
_PROVENANCE_REQUIRED = ("code", "command", "environment", "hardware")


def _check_jsonl(path: Path, problems: list[str], required: tuple[str, ...]) -> int:
    """Check every complete line parses and carries the required keys."""
    if not path.is_file():
        return 0
    count = 0
    with open(path, "rb") as handle:
        lines = handle.read().split(b"\n")
    # The final element is either empty (file ends in a newline) or a partial
    # line from an interrupted write, which readers are required to ignore.
    for number, raw in enumerate(lines[:-1], start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except ValueError:
            problems.append(f"{path.name}:{number}: not valid JSON")
            continue
        count += 1
        missing = [key for key in required if key not in record]
        if missing:
            problems.append(f"{path.name}:{number}: missing {', '.join(missing)}")
    return count


def validate_run_dir(root: Path, require_instrumented: bool = True) -> list[str]:
    """Return a list of problems. An empty list means the run directory is valid."""
    paths = RunPaths(Path(root))
    problems: list[str] = []
    if not paths.root.is_dir():
        return [f"{paths.root} is not a directory"]

    run = read_json(paths.run_json)
    if run is None:
        if require_instrumented:
            problems.append("run.json is missing or unreadable")
        elif not paths.launch_json.is_file():
            problems.append("neither run.json nor launch.json exists")
    else:
        for key in _RUN_REQUIRED:
            if key not in run:
                problems.append(f"run.json: missing {key}")
        if run.get("schema_version") != SCHEMA_VERSION:
            problems.append(f"run.json: schema_version is {run.get('schema_version')!r}")
        if run.get("id") != paths.run_id:
            problems.append("run.json: id does not match the directory name")

    status = read_json(paths.status_json)
    if status is None:
        problems.append("status.json is missing or unreadable")
    elif status.get("state") not in STATES:
        problems.append(f"status.json: unknown state {status.get('state')!r}")

    if run is not None:
        if read_json(paths.config_json) is None:
            problems.append("config.json is missing or unreadable")
        provenance = read_json(paths.provenance_json)
        if provenance is None:
            problems.append("provenance.json is missing or unreadable")
        else:
            for key in _PROVENANCE_REQUIRED:
                if key not in provenance:
                    problems.append(f"provenance.json: missing {key}")

    _check_jsonl(paths.scalars, problems, ("step", "t", "m"))
    _check_jsonl(paths.system, problems, ("t", "m"))
    _check_jsonl(paths.timing, problems, ("step", "t", "total"))
    _check_jsonl(paths.events, problems, ("t", "type"))
    return problems
