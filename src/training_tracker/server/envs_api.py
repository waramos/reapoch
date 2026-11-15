"""The dashboard's side of creating environments: the routes under `/api/envs`.

Looking is always allowed: which tools are installed, which environments the
tracker knows, the directories below the workspace roots, and the plan a
request would be carried out with. Starting something is allowed only when
the server was started with `tt serve --allow-actions`: a job, cancelling it,
and checking an environment, which starts its interpreter.

Even then a request cannot name a program, a file or a package index. It
names a tool, a Python version, a PyTorch build, packages, and a directory as
the id of a workspace root with a relative path below it. `validate_request`
checks every field. The plan is built here, from the validated request and
the programs found when the server started; steps sent by a client are never
read.

Every answer, the refusals included, goes out through the app's own response
class, which shows the store as `<store>` and a home directory as `~`:
argument lists, locations, problems and log lines are full of local paths.
See docs/api.md and docs/environments.md.
"""

from __future__ import annotations

import dataclasses
import os
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, Query, Request
from fastapi.responses import JSONResponse

from ..envs import (
    PYTHON_VERSIONS,
    Busy,
    JobManager,
    Machine,
    Step,
    Tool,
    check,
    describe_tools,
    detect_tools,
    equivalent_command,
    list_directories,
    list_environments,
    on_path,
    paste_text,
    plan,
    step_dict,
    this_machine,
    validate_request,
)

ACTIONS_OFF = "actions are off: start the dashboard with tt serve --allow-actions"
_ROOT_ID = re.compile(r"[0-9]{1,3}")
# No environment or backend has a longer name (see `settings._MAX_NAME`).
_MAX_NAME_CHARS = 100


@dataclass(frozen=True)
class Programs:
    """The programs environments are created with, as found when the server started.

    A request names a tool and a Python version. It never names a file: what
    is run is what is listed here.
    """

    tools: Mapping[str, Tool]
    # Interpreters venv can build on besides the server's own: "3.12" -> its path.
    pythons: Mapping[str, str] = field(default_factory=dict)


def find_programs() -> Programs:
    """Look for the tools and for other Python versions on `PATH`. Done once, at start-up.

    Each tool is asked for its version, which is the only thing the server
    starts without being asked. Another Python is looked for by its name
    alone, `python3.12`: nothing is started to find it, so a request for a
    plan never starts anything either.
    """
    pythons = {version: on_path(f"python{version}") for version in PYTHON_VERSIONS}
    return Programs(detect_tools(), {v: path for v, path in pythons.items() if path})


class _Refusal(Exception):
    """A request that is answered with an error: the status and the `detail` of the answer."""

    def __init__(self, status: int, detail: str | list[str]) -> None:
        super().__init__(status)
        self.status = status
        self.detail = detail


def _roots(machine: Machine) -> list[dict[str, str]]:
    """The places an environment can go, each with the id a request names it by.

    The label is the directory itself. The response shortens the store and a
    home directory in it like in any other text.
    """
    roots = [{"id": "store", "label": (machine.store / "envs").as_posix()}]
    for index, root in enumerate(machine.roots):
        roots.append({"id": str(index), "label": root.as_posix()})
    return roots


def attach(
    app: FastAPI,
    *,
    store: Path,
    actions: bool,
    programs: Programs | None,
    jobs: JobManager,
    respond: type[JSONResponse],
) -> None:
    """Add the `/api/envs` routes to the dashboard server.

    `actions` says whether the server was started with `--allow-actions`.
    `programs` is what was found at start-up; given None, they are looked for
    when a route first needs them. `respond` is the app's response class.
    """
    found: list[Programs] = [] if programs is None else [programs]
    looking = threading.Lock()

    def machine() -> Machine:
        """This machine by the settings in effect, with the programs found at start-up."""
        with looking:
            if not found:
                found.append(find_programs())
        described = this_machine(dict(found[0].tools))
        return dataclasses.replace(
            described,
            store=Path(os.path.abspath(store)),
            find_python=found[0].pythons.get,
        )

    def need_actions() -> None:
        if not actions:
            raise _Refusal(403, ACTIONS_OFF)

    def planned(body: Any) -> tuple[Any, list[Step]]:
        """The request a body holds, validated, and the plan the server makes for it."""
        current = machine()
        request, problems = validate_request(body, current, dashboard=True)
        if request is None:
            raise _Refusal(400, problems)
        return request, plan(request, current.tools)

    @app.exception_handler(_Refusal)
    async def refused(request: Request, exc: _Refusal) -> JSONResponse:
        # A problem may quote a directory, so it is cleaned like any other answer.
        return respond({"detail": exc.detail}, status_code=exc.status)

    @app.get("/api/envs/tools")
    def tools() -> dict[str, Any]:
        current = machine()
        return {"actions": actions, **describe_tools(current), "roots": _roots(current)}

    @app.get("/api/envs")
    def environments() -> dict[str, Any]:
        return {"envs": list_environments()}

    @app.post("/api/envs/plan")
    def make_plan(body: Any = Body(None)) -> dict[str, Any]:  # noqa: B008
        # Runs nothing and writes nothing: validation only looks at what is on disk.
        request, steps = planned(body)
        command = equivalent_command(request)
        return {
            "request": request.as_dict(),
            "location": request.location,
            "steps": [step_dict(step) for step in steps],
            "command": command,
            # The same command as one line to paste, quoted here and not in the
            # page: null when no quoting is safe in every shell of this platform.
            "command_text": paste_text(command, request.platform),
            "warnings": list(request.warnings),
        }

    @app.get("/api/envs/dirs")
    def directories(root: str = "", path: str = "") -> dict[str, Any]:
        current = machine()
        if root == "store":
            raise _Refusal(
                400, ["the store has no directories to choose from: an environment goes to envs"]
            )
        if not _ROOT_ID.fullmatch(root) or int(root) >= len(current.roots):
            raise _Refusal(400, ["the root must be the id of a workspace root"])
        try:
            listed, truncated = list_directories(current.roots[int(root)], path)
        except ValueError as exc:
            raise _Refusal(400, [str(exc)]) from None
        return {
            "root": root,
            "path": path,
            "parent": path.rpartition("/")[0] if path else None,
            "dirs": listed,
            "truncated": truncated,
        }

    @app.post("/api/envs/jobs", status_code=201)
    def start_job(body: Any = Body(None)) -> dict[str, Any]:  # noqa: B008
        need_actions()
        request, steps = planned(body)
        try:
            return {"job": jobs.start(request, steps)}
        except Busy as exc:
            raise _Refusal(409, str(exc)) from None
        except ValueError as exc:
            raise _Refusal(400, [str(exc)]) from None
        except OSError:
            raise _Refusal(500, "the job's log could not be created in the store") from None

    @app.get("/api/envs/jobs")
    def list_jobs() -> dict[str, Any]:
        return {"jobs": jobs.list_jobs()}

    @app.get("/api/envs/jobs/{env_job_id}")
    def job(env_job_id: str) -> dict[str, Any]:
        known = jobs.get(env_job_id)
        if known is None:
            raise _Refusal(404, "no such job")
        return {"job": known}

    @app.get("/api/envs/jobs/{env_job_id}/log")
    def job_log(env_job_id: str, after: int = Query(0, ge=0)) -> dict[str, Any]:
        log = jobs.log(env_job_id, after)
        if log is None:
            raise _Refusal(404, "no such job")
        return log

    @app.post("/api/envs/jobs/{env_job_id}/cancel")
    def cancel_job(env_job_id: str) -> dict[str, Any]:
        need_actions()
        stopped = jobs.cancel(env_job_id)
        if stopped is None:
            raise _Refusal(404, "no such job")
        return {"job": stopped}

    @app.post("/api/envs/check")
    def check_environment(body: Any = Body(None)) -> dict[str, Any]:  # noqa: B008
        # Starts the environment's interpreter with one fixed script, so it needs actions.
        need_actions()
        name = body.get("name") if isinstance(body, dict) and set(body) == {"name"} else None
        if not isinstance(name, str) or not 0 < len(name) <= _MAX_NAME_CHARS:
            raise _Refusal(400, ["the body must hold the name of an environment and nothing else"])
        try:
            return check(name)
        except LookupError:
            raise _Refusal(404, "no such environment") from None
