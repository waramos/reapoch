"""Validation of a run directory against the format in ARCHITECTURE.md §6."""

from __future__ import annotations

from pathlib import Path

from .._util import MAX_DEPTH, TooDeep, loads, read_json
from .layout import SCHEMA_VERSION, STATES, RunPaths

_RUN_REQUIRED = ("schema_version", "id", "name", "project", "created")
_PROVENANCE_REQUIRED = ("code", "command", "environment", "hardware")


def _check_jsonl(path: Path, problems: list[str], required: tuple[str, ...]) -> int:
    """Check every complete line parses as an object and carries the required keys."""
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
            record = loads(raw)
        except TooDeep:
            # As a line in someone else's bundle can be. Only the readers that keep
            # numbers alone, those of scalars.jsonl, take such a line.
            problems.append(f"{path.name}:{number}: nested more than {MAX_DEPTH} levels deep")
            continue
        except ValueError:
            problems.append(f"{path.name}:{number}: not valid JSON")
            continue
        count += 1
        if not isinstance(record, dict):
            problems.append(f"{path.name}:{number}: not an object")
            continue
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
    # A script that never called `tt.init()` has no run.json, config.json or provenance.json.
    # A run.json that is there but cannot be read is a fault, as in someone else's bundle.
    instrumented = run is not None or paths.run_json.exists()
    if run is None:
        if require_instrumented or instrumented:
            problems.append("run.json is missing or unreadable")
        elif not paths.launch_json.is_file():
            problems.append("neither run.json nor launch.json exists")
    elif not isinstance(run, dict):
        problems.append("run.json: not an object")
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
    elif not isinstance(status, dict):
        problems.append("status.json: not an object")
    elif status.get("state") not in STATES:
        problems.append(f"status.json: unknown state {status.get('state')!r}")

    if instrumented:
        config = read_json(paths.config_json)
        if config is None:
            problems.append("config.json is missing or unreadable")
        elif not isinstance(config, dict):
            problems.append("config.json: not an object")
        provenance = read_json(paths.provenance_json)
        if provenance is None:
            problems.append("provenance.json is missing or unreadable")
        elif not isinstance(provenance, dict):
            problems.append("provenance.json: not an object")
        else:
            for key in _PROVENANCE_REQUIRED:
                if key not in provenance:
                    problems.append(f"provenance.json: missing {key}")

    _check_jsonl(paths.scalars, problems, ("step", "t", "m"))
    _check_jsonl(paths.system, problems, ("t", "m"))
    _check_jsonl(paths.timing, problems, ("step", "t", "total"))
    _check_jsonl(paths.events, problems, ("t", "type"))
    return problems
