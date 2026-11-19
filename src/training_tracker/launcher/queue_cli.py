"""`tt queue`. Wired into the parser with `register(sub)`. `tt sweep` is `sweep_cli.py`."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from . import queue as jobs
from .guard import AGENT_REFUSAL_CODE, LaunchLockedError, require_budget, require_yes

_COMMAND_WIDTH = 60
_FINISHED_SHOWN = 10


def _cli():  # noqa: ANN202
    # Imported on use: launcher/cli.py imports this module, so a top-level
    # import back would be circular.
    from . import cli

    return cli


# --- worker ----------------------------------------------------------------


def _announce(job: dict[str, Any], remaining: int) -> None:
    print(
        f"[tt] queue: starting {job['id']} ({remaining} more queued)", file=sys.stderr, flush=True
    )


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from exc
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def _run_worker(
    keep_alive: float,
    max_jobs: int | None,
    quiet: bool,
    *,
    max_runs: int | None = None,
    max_minutes: float | None = None,
) -> int:
    ended_by: list[str] = []
    try:
        ran = jobs.run_worker(
            keep_alive=keep_alive,
            max_jobs=max_jobs,
            echo=not quiet,
            on_start=_announce,
            max_runs=max_runs,
            max_minutes=max_minutes,
            on_limit=ended_by.append,
        )
    except LaunchLockedError as exc:
        print(f"tt queue: {exc}", file=sys.stderr)
        return AGENT_REFUSAL_CODE
    except RuntimeError as exc:
        raise SystemExit(f"tt queue: {exc}") from None
    failed = sum(1 for job in ran if job["state"] == "failed")
    print(f"[tt] queue: ran {len(ran)} job(s), {failed} failed", file=sys.stderr, flush=True)
    if "max_runs" in ended_by:
        print(
            f"[tt] queue: stopped because --max-runs ({max_runs}) was reached",
            file=sys.stderr,
            flush=True,
        )
    elif "max_minutes" in ended_by:
        print(
            f"[tt] queue: stopped because --max-minutes ({max_minutes:g}) was reached",
            file=sys.stderr,
            flush=True,
        )
    return 1 if failed else 0


# --- tt queue ----------------------------------------------------------------


def _queue_add(args: argparse.Namespace) -> int:
    cli = _cli()
    command = cli.command_from_args(args, "tt queue add")
    for request in cli.build_requests(args, command):
        job = jobs.add(request, cwd=Path.cwd())
        print(f"queued {job['id']}")
    return 0


def _shorten(text: str, width: int = _COMMAND_WIDTH) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


def _why_failed(job: dict[str, Any]) -> str:
    """A failed job's note, or its run's exit code where the launch itself went well."""
    if job.get("note"):
        return str(job["note"])
    return f"exit code {job['exit_code']}" if job.get("exit_code") is not None else ""


def _queue_ls(args: argparse.Namespace) -> int:
    # A waiting job's file holds the command as it will be run. What is printed
    # here, as a table or as JSON, never includes a credential given in it.
    everything = [jobs.without_credentials(job) for job in jobs.list_jobs()]
    if args.all:
        shown = everything
    else:
        active = [j for j in everything if j["state"] in ("queued", "running")]
        finished = [j for j in everything if j["state"] in jobs.TERMINAL_STATES]
        shown = sorted(active + finished[-_FINISHED_SHOWN:], key=jobs._sort_key)
    if args.json:
        print(json.dumps(shown))
        return 0
    if not shown:
        print("queue is empty")
        return 0
    cli = _cli()
    rows = [
        [
            job["id"],
            job["state"],
            (job.get("request") or {}).get("backend") or "-",
            job.get("run_id") or "-",
            cli._fmt_time(job.get("created")),
            _shorten(" ".join((job.get("request") or {}).get("command") or [])),
            _shorten(_why_failed(job)) if job["state"] == "failed" else "",
        ]
        for job in shown
    ]
    print(cli._table(["ID", "STATE", "BACKEND", "RUN", "CREATED", "COMMAND", "NOTE"], rows))
    return 0


def _queue_run(args: argparse.Namespace) -> int:
    if not require_budget(args.max_runs, args.max_minutes, "tt queue run"):
        return AGENT_REFUSAL_CODE
    return _run_worker(
        args.keep_alive,
        args.max_jobs,
        args.quiet,
        max_runs=args.max_runs,
        max_minutes=args.max_minutes,
    )


def _queue_rm(args: argparse.Namespace) -> int:
    try:
        job = jobs.get(args.job)
        if job["state"] == "running":
            raise ValueError(
                f"job {job['id']} is running and cannot be cancelled; "
                f"use `tt stop {job.get('run_id') or '<run_id>'}` instead"
            )
        if job["state"] != "queued":
            raise ValueError(f"job {job['id']} is already {job['state']}")
    except (LookupError, ValueError) as exc:
        raise SystemExit(f"tt queue rm: {exc}") from None
    if not require_yes(args, "tt queue rm", f"cancel queued job {job['id']}"):
        return AGENT_REFUSAL_CODE
    try:
        job = jobs.cancel(job["id"])
    except (LookupError, ValueError) as exc:
        raise SystemExit(f"tt queue rm: {exc}") from None
    print(f"cancelled {job['id']}")
    return 0


def _queue_stop(args: argparse.Namespace) -> int:
    jobs.request_stop()
    print("stop requested: the worker will exit after its current job")
    return 0


def _queue_clear(args: argparse.Namespace) -> int:
    finished = jobs.list_jobs(set(jobs.TERMINAL_STATES))
    if not require_yes(
        args,
        "tt queue clear",
        f"delete {len(finished)} finished queue job record(s)",
    ):
        return AGENT_REFUSAL_CODE
    print(f"removed {jobs.clear()} finished job(s)")
    return 0


# --- registration ------------------------------------------------------------


def register(sub: Any) -> None:
    """Add `queue` to the top-level subparsers."""
    add_run_arguments = _cli().add_run_arguments

    queue = sub.add_parser(
        "queue",
        help="queue training commands and run them one at a time",
        epilog=(
            "examples:\n  tt queue add --backend rocm -- python train.py epochs=10\n  tt queue ls"
        ),
    )
    actions = queue.add_subparsers(dest="queue_action", required=True)

    p = actions.add_parser(
        "add",
        help="queue a command: tt queue add [options] -- COMMAND",
        epilog="example:\n  tt queue add --backend rocm -- python train.py epochs=10",
    )
    add_run_arguments(p)
    p.set_defaults(func=_queue_add)

    p = actions.add_parser(
        "ls",
        help="list queued, running and recent jobs",
        epilog="example:\n  tt queue ls",
    )
    p.add_argument("--all", action="store_true", help="show every job, including old finished ones")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_queue_ls)

    p = actions.add_parser(
        "run",
        help="run queued jobs in the foreground, one at a time",
        epilog="example:\n  tt queue run",
    )
    p.add_argument(
        "--keep-alive",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="wait this long for new jobs once the queue is empty",
    )
    p.add_argument("--max-jobs", type=int, metavar="N")
    p.add_argument(
        "--max-runs",
        type=_positive_int,
        metavar="N",
        help="stop after running at most N queued jobs",
    )
    p.add_argument(
        "--max-minutes",
        type=_positive_float,
        metavar="M",
        help="stop starting new jobs after M minutes and ask any active job to stop at a step",
    )
    p.add_argument("--quiet", action="store_true", help="do not echo the jobs' output")
    p.set_defaults(func=_queue_run)

    p = actions.add_parser(
        "rm",
        help="cancel a queued job",
        epilog="example:\n  tt queue rm JOB_ID",
    )
    p.add_argument("job", help="job id or unique id suffix")
    p.add_argument("--yes", action="store_true", help="confirm cancelling the job in agent mode")
    p.set_defaults(func=_queue_rm)

    p = actions.add_parser(
        "stop",
        help="ask the worker to exit after its current job",
        epilog="example:\n  tt queue stop",
    )
    p.set_defaults(func=_queue_stop)

    p = actions.add_parser(
        "clear",
        help="remove the records of finished jobs",
        epilog="example:\n  tt queue clear",
    )
    p.add_argument(
        "--yes", action="store_true", help="confirm deleting finished job records in agent mode"
    )
    p.set_defaults(func=_queue_clear)
