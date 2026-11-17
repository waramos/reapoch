"""`tt queue` and `tt sweep`. Wired into the parser with `register(sub)`."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from . import queue as jobs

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


def _run_worker(keep_alive: float, max_jobs: int | None, quiet: bool) -> int:
    try:
        ran = jobs.run_worker(
            keep_alive=keep_alive, max_jobs=max_jobs, echo=not quiet, on_start=_announce
        )
    except RuntimeError as exc:
        raise SystemExit(f"tt queue: {exc}") from None
    failed = sum(1 for job in ran if job["state"] == "failed")
    print(f"[tt] queue: ran {len(ran)} job(s), {failed} failed", file=sys.stderr, flush=True)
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
    return _run_worker(args.keep_alive, args.max_jobs, args.quiet)


def _queue_rm(args: argparse.Namespace) -> int:
    try:
        job = jobs.cancel(args.job)
    except (LookupError, ValueError) as exc:
        raise SystemExit(f"tt queue rm: {exc}") from None
    print(f"cancelled {job['id']}")
    return 0


def _queue_stop(args: argparse.Namespace) -> int:
    jobs.request_stop()
    print("stop requested: the worker will exit after its current job")
    return 0


def _queue_clear(args: argparse.Namespace) -> int:
    print(f"removed {jobs.clear()} finished job(s)")
    return 0


# --- tt sweep ----------------------------------------------------------------


def _sweep(args: argparse.Namespace) -> int:
    cli = _cli()
    grid: dict[str, list[str]] = {}
    for text in args.grid or []:
        try:
            key, values = jobs.parse_grid_argument(text)
        except ValueError as exc:
            raise SystemExit(f"tt sweep: bad --grid: {exc}") from None
        grid[key] = values
    if not grid:
        raise SystemExit("tt sweep: give at least one --grid KEY=V1,V2")
    if args.random is not None and args.random < 1:
        raise SystemExit("tt sweep: --random must be at least 1")
    command = cli.command_from_args(args, "tt sweep")
    combos = jobs.expand_grid(grid, random_count=args.random, seed=args.seed)
    if not combos:
        raise SystemExit("tt sweep: the grid has no combinations")
    group = args.group or f"sweep-{datetime.now().strftime('%m%d-%H%M%S')}"
    requests = cli.build_requests(args, command)
    cwd = Path.cwd()
    count = 0
    for params in combos:
        extra = [f"{key}={value}" for key, value in params.items()]
        for base in requests:
            count += 1
            request = dataclasses.replace(
                base,
                command=[*base.command, *extra],
                group=group,
                name=f"{args.name}-{count}" if args.name else None,
                tags=list(base.tags),
            )
            jobs.add(request, cwd=cwd, sweep={"id": group, "params": dict(params)})
    print(f"queued {count} jobs in group {group}")
    if args.run:
        return _run_worker(0.0, None, args.quiet)
    return 0


# --- registration ------------------------------------------------------------


def register(sub: Any) -> None:
    """Add `queue` and `sweep` to the top-level subparsers."""
    add_run_arguments = _cli().add_run_arguments

    queue = sub.add_parser("queue", help="queue training commands and run them one at a time")
    actions = queue.add_subparsers(dest="queue_action", required=True)

    p = actions.add_parser("add", help="queue a command: tt queue add [options] -- COMMAND")
    add_run_arguments(p)
    p.set_defaults(func=_queue_add)

    p = actions.add_parser("ls", help="list queued, running and recent jobs")
    p.add_argument("--all", action="store_true", help="show every job, including old finished ones")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_queue_ls)

    p = actions.add_parser("run", help="run queued jobs in the foreground, one at a time")
    p.add_argument(
        "--keep-alive",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="wait this long for new jobs once the queue is empty",
    )
    p.add_argument("--max-jobs", type=int, metavar="N")
    p.add_argument("--quiet", action="store_true", help="do not echo the jobs' output")
    p.set_defaults(func=_queue_run)

    p = actions.add_parser("rm", help="cancel a queued job")
    p.add_argument("job", help="job id or unique id suffix")
    p.set_defaults(func=_queue_rm)

    p = actions.add_parser("stop", help="ask the worker to exit after its current job")
    p.set_defaults(func=_queue_stop)

    p = actions.add_parser("clear", help="remove the records of finished jobs")
    p.set_defaults(func=_queue_clear)

    p = sub.add_parser("sweep", help="queue one job per hyperparameter combination")
    add_run_arguments(p)
    p.add_argument(
        "--grid",
        action="append",
        metavar="KEY=V1,V2",
        help="values to try for KEY, passed as KEY=VALUE after the command; repeatable",
    )
    p.add_argument("--random", type=int, metavar="N", help="sample N combinations instead of all")
    p.add_argument("--seed", type=int, default=0, help="seed for --random")
    p.add_argument("--run", action="store_true", help="start the worker right away")
    p.set_defaults(func=_sweep)
