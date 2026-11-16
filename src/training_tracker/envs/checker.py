"""`tt env check`: start an environment's interpreter and ask what it has.

Standard library only.

The interpreter is started the way `tt run` starts a training command: through
`envspec.build`, with the tracker's own package made importable through
`PYTHONPATH`. What it runs is one fixed script, `probe.py`, given as an
argument list. Nothing from a request reaches the command line.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from ..launcher import envspec
from ..launcher.supervisor import _sdk_path
from . import registry
from .probe import PREFIX
from .runner import Stopped, run_command
from .tools import on_path

PROBE = Path(__file__).with_name("probe.py")
# Importing torch for the first time can take a while on a cold disk.
CHECK_TIMEOUT_S = 180.0
_FIELDS = ("python", "torch", "backend", "device", "tracker_importable", "error")


def _command(entry: Any) -> tuple[list[str], dict[str, str]]:
    """The argument list and the environment variables that start the probe.

    Raises FileNotFoundError or ValueError if the environment cannot be started.
    """
    spec = envspec.from_config(entry, Path.cwd())
    argv, env = envspec.build(spec, [sys.executable, str(PROBE)], dict(os.environ))
    env["PYTHONPATH"] = os.pathsep.join(p for p in (_sdk_path(), env.get("PYTHONPATH", "")) if p)
    if not os.path.isabs(argv[0]):
        # A pixi environment is started through pixi, which is looked for on
        # PATH and nowhere else.
        program = on_path(argv[0], env.get("PATH") or env.get("Path"))
        if program is None:
            raise FileNotFoundError(f"{argv[0]} is not installed: it was not found on PATH")
        argv[0] = program
    return argv, env


def _answer(lines: list[str]) -> dict[str, Any] | None:
    """What the probe printed, or None if it printed nothing that can be read."""
    for line in reversed(lines):
        if line.startswith(PREFIX):
            try:
                data = json.loads(line[len(PREFIX) :])
            except ValueError:
                return None
            return data if isinstance(data, dict) else None
    return None


def check(name: str, timeout: float = CHECK_TIMEOUT_S) -> dict[str, Any]:
    """Start the interpreter of an environment and report what it found.

    Returns `{"name", "ok", "python", "torch", "backend", "device",
    "tracker_importable", "error"}`. `ok` means the interpreter started, the
    tracker can be imported in it, and nothing went wrong on the way. `torch`,
    `backend` and `device` are None in an environment without PyTorch. Raises
    LookupError if nothing is called `name`.
    """
    found = registry.find(name)
    if found is None:
        raise LookupError(f"no environment or backend is called {name}")
    report: dict[str, Any] = {"name": found.name, "ok": False}
    report.update({key: None for key in _FIELDS}, tracker_importable=False)
    lines: list[str] = []
    try:
        argv, env = _command(found.entry)
        # Stopped with everything it started at the time limit: a pixi
        # environment's interpreter is a child of pixi, not of this process.
        code = run_command(argv, lines.append, env=env, deadline=time.monotonic() + timeout)
    except Stopped:
        report["error"] = f"the interpreter did not answer within {timeout:g} seconds"
        return report
    except (FileNotFoundError, ValueError) as exc:
        report["error"] = str(exc)
        return report
    except OSError as exc:
        report["error"] = f"the interpreter could not be started: {exc.strerror or exc}"
        return report
    answer = _answer(lines)
    if answer is None:
        said = [line for line in lines if line.strip()]
        report["error"] = f"the interpreter ended with exit code {code}" + (
            f": {said[-1]}" if said else ""
        )
        return report
    report.update({key: answer.get(key) for key in _FIELDS})
    report["ok"] = report["error"] is None and report["tracker_importable"] is True
    return report
