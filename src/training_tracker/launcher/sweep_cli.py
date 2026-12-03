"""`tt sweep`: a grid of jobs for the queue, or a search that trains its candidates in stages.

Without `--cuts`, `tt sweep` queues one job for each candidate, as it always did. With
`--cuts` it runs a search in the foreground: every candidate to the first cut, the best on
from their checkpoints, the winner again on new seeds (`launcher/sweep.py`).

    tt sweep noise --seeds 3 --metric val/dice -- python train.py
    tt sweep --grid lr=1e-3,3e-3 --cuts 2,5 --metric val/dice --mode max -- python train.py
    tt sweep plan --grid ... --cuts 2,5 --metric val/dice --like RUN --within 3h
    tt sweep report ID        tt sweep continue ID        tt sweep ls

The words `noise`, `plan`, `report`, `continue` and `ls` are read where the command would
start, so a program of one of those names has to be given after `--`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from ..store import search
from ..store.reader import list_runs
from . import queue as jobs
from . import sweep as sweeps
from .guard import AGENT_REFUSAL_CODE, LaunchLockedError, require_budget
from .queue_cli import _positive_float, _positive_int

_ACTIONS = ("noise", "plan", "report", "continue", "ls")
_parser: argparse.ArgumentParser | None = None


def _cli():  # noqa: ANN202
    from . import cli  # imported on use: launcher/cli.py imports this module

    return cli


def _stamp() -> str:
    return datetime.now().strftime("%m%d-%H%M%S")


def _say(text: str) -> None:
    print(f"[tt] sweep: {text}", file=sys.stderr, flush=True)


def parse_duration(text: str) -> float:
    """`90m`, `3h`, `1h30m`, `45s` or a plain number of seconds, as seconds."""
    text = text.strip().lower()
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    parts = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?", text)
    if not text or parts is None:
        raise ValueError(f"cannot read {text!r} as a time: write 90m, 3h, 1h30m or 45s")
    hours, minutes, seconds = (float(part) if part else 0.0 for part in parts.groups())
    return hours * 3600 + minutes * 60 + seconds


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{secs:02d}s" if minutes else f"{secs}s"


def _numbers(text: str | None, what: str) -> list[int]:
    try:
        return [int(part) for part in (text or "").split(",") if part.strip()]
    except ValueError:
        raise SystemExit(f"tt sweep: {what} takes whole numbers separated by commas") from None


def _metric(args: argparse.Namespace, ranked: bool = True) -> tuple[str, str]:
    """The metric candidates are judged by and its direction: given, or the project's own.

    `ranked` is false where the direction does not matter (the spread between seeds).
    """
    from .. import settings

    effective = settings.load()
    metric = args.metric or effective.get("checkpoints.best_metric")
    if not metric:
        raise SystemExit(
            "tt sweep: name the metric to judge by with --metric and its direction with --mode "
            "(max when larger is better), or set [checkpoints] best_metric and mode for the "
            "project"
        )
    if ranked and args.metric and not args.mode:
        # The project's mode belongs to the project's metric. Guessing it for another one
        # would rank a Dice like a loss and keep the worst candidates.
        raise SystemExit(
            f"tt sweep: say which way {args.metric} is better: --mode max (larger) or "
            "--mode min (smaller)"
        )
    return metric, args.mode or effective.get("checkpoints.mode") or "min"


def _resolve_runs(refs: list[str]) -> list[Any]:
    cli = _cli()
    return [cli._resolve(ref) for ref in refs]


# --- candidates -------------------------------------------------------------------------


def _candidates(args: argparse.Namespace) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """The candidates to start with, and how they were chosen."""
    grid: dict[str, list[str]] = {}
    for text in args.grid or []:
        try:
            key, values = jobs.parse_grid_argument(text)
        except ValueError as exc:
            raise SystemExit(f"tt sweep: bad --grid: {exc}") from None
        grid[key] = values
    space: dict[str, dict[str, Any]] = {}
    for text in args.space or []:
        try:
            key, spec = search.parse_space(text)
        except ValueError as exc:
            raise SystemExit(f"tt sweep: bad --space: {exc}") from None
        space[key] = spec
    if grid and space:
        raise SystemExit("tt sweep: give --grid or --space, not both")
    if not grid and not space:
        raise SystemExit("tt sweep: give at least one --grid KEY=V1,V2 or --space KEY=KIND:...")
    if args.random is not None and args.random < 1:
        raise SystemExit("tt sweep: --random must be at least 1")
    if args.sampler == "optuna":
        if not space:
            raise SystemExit("tt sweep: --sampler optuna proposes from a --space")
        trials = args.trials or args.random
        if not trials:
            raise SystemExit("tt sweep: --sampler optuna needs --trials N")
        if not args.cuts:
            raise SystemExit(
                "tt sweep: --sampler optuna runs as a search, which needs --cuts (the epochs "
                "at which candidates are compared)"
            )
        batch = max(1, min(args.batch or max(1, round(trials / 3)), trials))
        sampler = {"kind": "optuna", "space": space, "trials": trials, "batch": batch,
                   "seed": args.seed}  # fmt: skip
        from . import sweep_optuna

        try:
            first = sweep_optuna.propose(
                {"sampler": sampler, "candidates": [], "mode": args.mode or "min"}, batch
            )
        except sweeps.SweepError as exc:
            raise SystemExit(f"tt sweep: {exc}") from None
        return first, sampler
    if args.trials or args.batch:
        raise SystemExit("tt sweep: --trials and --batch belong to --sampler optuna")
    if space:
        if not args.random:
            raise SystemExit("tt sweep: with --space, say how many candidates: --random N")
        return search.sample_space(space, args.random, args.seed), {
            "kind": "random",
            "space": space,
            "seed": args.seed,
        }
    combos = jobs.expand_grid(grid, random_count=args.random, seed=args.seed)
    if not combos:
        raise SystemExit("tt sweep: the grid has no combinations")
    return combos, {"kind": "grid" if args.random is None else "random", "grid": grid}


# --- the plan ---------------------------------------------------------------------------


def _plan(
    args: argparse.Namespace, count: int, cuts: list[int], keep: list[int], metric: str
) -> dict[str, Any] | None:
    """The forecast for a search, when there is a run to take the pace from. None otherwise."""
    reference = None
    if args.like:
        reference = _resolve_runs([args.like])[0]
    elif args.noise:
        try:
            runs = sweeps.load(args.noise).get("runs") or []
        except LookupError as exc:
            raise SystemExit(f"tt sweep: {exc}") from None
        reference = _resolve_runs(runs[:1])[0] if runs else None
    if reference is None:
        return None
    try:
        pace = search.timing(reference, metric)
    except ValueError as exc:
        raise SystemExit(f"tt sweep: {exc}") from None
    epochs = args.epochs or pace["epochs"]
    try:
        work = search.stages(count, cuts, keep, epochs, args.confirm_seeds, args.audit)
    except ValueError as exc:
        raise SystemExit(f"tt sweep: {exc}") from None
    plan = search.forecast(work, pace, epochs, max(1, pace["checkpoints_kept"] or 3))
    plan["cut_window"] = args.cut_window or sweeps.DEFAULT_CUT_WINDOW
    config = reference.config()
    keys = {key for text in (args.grid or args.space or []) for key in [text.split("=", 1)[0]]}
    plan["pace_settings"] = {key: config[key] for key in sorted(keys) if key in config}
    plan.update(pace=pace, epochs_each=epochs, candidates=count, cuts=cuts, keep=keep)
    if args.within:
        limit = parse_duration(args.within)
        plan["within"] = limit
        plan["fits"] = plan["seconds"] <= limit
        if not plan["fits"]:
            plan["candidates_that_fit"] = search.fitting(
                limit, pace, cuts, args.keep_given, epochs, args.confirm_seeds, args.audit, count
            )
    return plan


def _print_plan(plan: dict[str, Any]) -> None:
    cli = _cli()
    kept = ", then ".join(str(k) for k in plan["keep"])
    cuts = " and ".join(str(c) for c in plan["cuts"])
    print(
        f"{plan['candidates']} candidates, cut at epoch{'s' if len(plan['cuts']) > 1 else ''} "
        f"{cuts} of {plan['epochs_each']}, keeping {kept}"
    )
    if plan.get("cut_window", 1) > 1:
        print(f"Cut window {plan['cut_window']}; the forecast is unchanged by the window.")
    rows = [
        [stage["name"], stage["runs"], stage["epochs"], _duration(stage["seconds"])]
        for stage in plan["stages"]
    ]
    print(cli._table(["STAGE", "RUNS", "EPOCHS EACH", "TIME"], rows))
    pace = plan["pace"]
    print(
        f"In all: {plan['epochs']} epochs, the work of {plan['full_runs']:.1f} full trainings, "
        f"about {_duration(plan['seconds'])}. Without cuts, the same candidates"
        + (" and repeats" if plan["grid_full_runs"] > plan["candidates"] else "")
        + f" would be {plan['grid_full_runs']} full trainings, about "
        f"{_duration(plan['grid_seconds'])}."
    )
    print(
        f"The pace is run {pace['run']}'s: {pace['epoch_seconds']:.1f} s an epoch with its "
        f"evaluation and checkpoint, {pace['start_seconds']:.1f} s to start or resume."
    )
    settings = ", ".join(f"{key}={value}" for key, value in plan.get("pace_settings", {}).items())
    if settings:
        print(f"Pace run settings for candidate keys: {settings}.")
    print(
        "Candidates which change the size of the model or the data can run at a different "
        "pace than the forecast assumes."
    )
    if plan["disk_bytes"] is not None:
        print(
            f"Disk: about {plan['disk_bytes'] / 1e6:.0f} MB of checkpoints for {plan['runs']} "
            f"runs ({pace['checkpoint_bytes'] / 1e6:.1f} MB each, as many kept as run "
            f"{pace['run']} kept). `tt gc` removes those of the candidates that were cut."
        )
    if "within" in plan:
        if plan["fits"]:
            print(f"That fits in {_duration(plan['within'])}.")
        else:
            fit = plan["candidates_that_fit"]
            print(
                f"That does not fit in {_duration(plan['within'])}. "
                + (f"{fit} candidates would." if fit else "Not even one candidate would.")
            )


# --- the report -------------------------------------------------------------------------


def _noise_of(record: dict[str, Any]) -> dict[str, Any] | None:
    if not record.get("noise"):
        return None
    try:
        return sweeps.load(record["noise"])
    except LookupError:
        return None


def _print_report(record: dict[str, Any]) -> None:
    cli = _cli()
    record = sweeps.shown(record)
    summary = sweeps.report(record, _noise_of(record))
    sensors = {e["sensor"] for e in summary["energy"]["candidates"] if e["measured"]}
    cuts = record["cuts"]
    where = ", ".join(str(cut) for cut in cuts) or "none"
    print(
        f"Search {record['id']}: {record['state']}. {len(record['candidates'])} candidates "
        f"judged by {record['metric']} ({'larger' if record['mode'] == 'max' else 'smaller'} "
        f"is better), cut at epoch {where}; {_duration(record.get('seconds') or 0)} of training."
    )
    if record.get("failure"):
        print(f"It stopped: {record['failure']}")
    rows = []
    for candidate in record["candidates"]:
        row = [candidate["id"], " ".join(f"{k}={v}" for k, v in candidate["params"].items())]
        for index in range(len(cuts)):
            entry = candidate["cuts"][index] if len(candidate["cuts"]) > index else None
            if not entry:
                row.append("-")
            elif entry.get("failed"):
                row.append("failed")
            else:
                mark = "kept" if entry.get("kept") else "cut"
                row.append(
                    f"{cli._fmt_number(entry.get('score', entry['value']))} "
                    f"({entry.get('rank', '-')}, {mark})"
                )
        final = candidate.get("final")
        if not final:
            row.append("-")
        elif final.get("failed"):
            row.append("failed")
        else:
            row.append(
                cli._fmt_number(final["value"]) + (" (audit)" if candidate.get("audit") else "")
            )
        energy = next(
            e for e in summary["energy"]["candidates"] if e["candidate"] == candidate["id"]
        )
        # The sensor is named once under the table, unless candidates differ in it.
        row.append(
            (cli.fmt_energy(energy["kwh"]) if energy["measured"] else "not measured")
            + (f" ({energy['sensor']})" if len(sensors) > 1 else "")
        )
        row.append(candidate.get("run") or "-")
        rows.append(row)
    headers = [
        "#",
        "CHANGES",
        *[f"EPOCH {cut} (PLACE)" for cut in cuts],
        "END",
        "GPU ENERGY",
        "RUN",
    ]
    print(cli._table(headers, rows))
    for entry in record.get("confirm") or []:
        value = "failed" if entry.get("value") is None else cli._fmt_number(entry["value"])
        print(
            f"  candidate {entry['candidate']} with {record['seed_key']}={entry['seed']}: "
            f"{value}  {entry.get('run') or ''}"
        )
    print()
    energy = summary["energy"]
    print(
        f"GPU energy (GPU only, not wall power; sensor: {energy['total']['sensor']}), "
        f"for {energy['candidates_measured']} of {energy['candidates_count']} candidates:"
    )
    for name in ("training", "audit", "confirmation", "total", "noise"):
        value = energy[name]
        figure = cli.fmt_energy(value["kwh"]) if value["measured"] else "not measured"
        print(f"  {name + ':':<14} {figure}")
    estimate = energy["saved_estimate"]
    print(
        "Cuts saved (estimate from each candidate's pace before the cut): "
        f"{cli.fmt_energy(estimate['kwh'])}."
    )
    account = energy["account"]
    if account.get("live_price"):
        from ..store.prices import describe

        print(describe(account["live_price"]))
    if account["cost"] is not None:
        print(f"Electricity cost: {cli.fmt_cost(account['cost'], account['currency'])}")
    if account["co2e_g"] is not None:
        print(f"Carbon: {cli.fmt_co2e(account['co2e_g'])} CO2e")
    statements = account["statements"]
    if energy["total"]["measured"]:
        print(statements["measured"])
    if account["other_kwh"] is not None:
        print(statements["other_watts"])
    if account["co2e_g"] is not None:
        if statements["carbon_source"]:
            print(statements["carbon_source"])
        print(statements["carbon_caveat"])
    if account["cost"] is not None:
        print(statements["cost_caveat"])
    if not energy["audit_split_complete"]:
        print(
            "Audit split unavailable: missing stretch events or cut timestamps; "
            "its measured energy remains in training and in the total."
        )
    print("Noise measurement is reusable and excluded from the total.")
    for sentence in summary["sentences"]:
        print(sentence)
    if not record.get("noise") and cuts:
        print(
            "No seed noise was measured for this search, so it cannot say whether the gaps at "
            "the cuts are larger than what a seed alone does. "
            "`tt sweep noise --seeds 3 -- COMMAND` measures it; give its name with --noise."
        )
    for note in record.get("notes") or []:
        print(note["text"])
    if record["state"] not in sweeps.FINAL_STATES and record["state"] != "new":
        print(f"`tt sweep continue {record['id']}` goes on with it.")


# --- the actions ------------------------------------------------------------------------


def _report(argv: list[str]) -> int:
    parser = _cli().Parser(
        prog="tt sweep report",
        description="what a search found",
        epilog="example:\n  tt sweep report NAME",
    )
    parser.add_argument("search", help="its name, or a part of it")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        record = sweeps.load(args.search)
    except LookupError as exc:
        raise SystemExit(f"tt sweep report: {exc}") from None
    if record.get("kind") == "noise":
        return _show_noise(record, None, args.json)
    if args.json:
        shown = sweeps.shown(record)
        print(json.dumps({"search": shown, "report": sweeps.report(shown, _noise_of(record))}))
        return 0
    _print_report(record)
    return 0


def _ls(argv: list[str]) -> int:
    parser = _cli().Parser(
        prog="tt sweep ls",
        description="searches and noise",
        epilog="example:\n  tt sweep ls",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    records = [sweeps.shown(record) for record in sweeps.list_records()]
    if args.json:
        print(json.dumps(records))
        return 0
    if not records:
        print("no searches yet")
        return 0
    cli = _cli()
    rows = []
    for record in records:
        if record["kind"] == "noise":
            what = f"spread of {record['metric']} over {len(record['runs'])} runs"
            rows.append([record["id"], "noise", "-", cli._fmt_time(record.get("created")), what])
        else:
            what = f"{len(record['candidates'])} candidates by {record['metric']}"
            rows.append(
                [
                    record["id"],
                    "search",
                    record["state"],
                    cli._fmt_time(record.get("created")),
                    what,
                ]
            )
    print(cli._table(["NAME", "KIND", "STATE", "CREATED", "WHAT"], rows))
    return 0


def _go(
    record_id: str,
    within: str | None,
    quiet: bool,
    *,
    max_runs: int | None = None,
    max_minutes: float | None = None,
) -> int:
    """Run a search (again), print what it found, and say how it ended."""
    try:
        limit = parse_duration(within) if within else None
    except ValueError as exc:
        raise SystemExit(f"tt sweep: {exc}") from None
    propose = None
    if (sweeps.load(record_id).get("sampler") or {}).get("kind") == "optuna":
        from . import sweep_optuna

        propose = sweep_optuna.propose
    try:
        record = sweeps.run(
            record_id,
            within=limit,
            max_runs=max_runs,
            max_minutes=max_minutes,
            echo=not quiet,
            say=_say,
            propose=propose,
        )
    except LaunchLockedError as exc:
        print(f"tt sweep: {exc}", file=sys.stderr)
        return AGENT_REFUSAL_CODE
    except sweeps.SweepError as exc:
        print(f"tt sweep: {exc}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        raise SystemExit(f"tt sweep: {exc}") from None
    _print_report(record)
    if record["state"] == "out_of_time":
        print(f"The time allowed ({_duration(limit or 0)}) is spent.")
    elif record["state"] == "max_runs":
        print(f"Stopped because --max-runs ({max_runs}) was reached.")
    elif record["state"] == "max_minutes":
        print(f"Stopped because --max-minutes ({max_minutes:g}) was reached.")
    return 0 if record["state"] == "done" else 2


def _continue(argv: list[str]) -> int:
    parser = _cli().Parser(
        prog="tt sweep continue",
        description="go on with a search that paused",
        epilog="example:\n  tt sweep continue NAME",
    )
    parser.add_argument("search", help="its name, or a part of it")
    parser.add_argument("--within", metavar="TIME", help="stop when this much time is spent")
    parser.add_argument(
        "--max-runs", type=_positive_int, metavar="N", help="stop after starting at most N runs"
    )
    parser.add_argument(
        "--max-minutes",
        type=_positive_float,
        metavar="M",
        help="stop starting new runs after M minutes and ask any active run to stop at a step",
    )
    parser.add_argument("--quiet", action="store_true", help="do not echo the runs' output")
    args = parser.parse_args(argv)
    try:
        record = sweeps.load(args.search)
    except LookupError as exc:
        raise SystemExit(f"tt sweep continue: {exc}") from None
    if not require_budget(args.max_runs, args.max_minutes, "tt sweep continue"):
        return AGENT_REFUSAL_CODE
    return _go(
        record["id"],
        args.within,
        args.quiet,
        max_runs=args.max_runs,
        max_minutes=args.max_minutes,
    )


def _show_noise(record: dict[str, Any], difference: float | None, as_json: bool) -> int:
    cli = _cli()
    if as_json:
        print(json.dumps(record))
        return 0
    print(
        f"Spread of {record['metric']} between {len(record['runs'])} runs that differ in "
        f"their seed ({record['id']})"
    )
    rows = [
        [
            row["evaluation"],
            row["step"],
            cli._fmt_number(row["mean"]),
            cli._fmt_number(row["spread"]),
            cli._fmt_number(search.CLEAR * row["spread"]),
        ]
        for row in record["evaluations"]
    ]
    print(cli._table(["EPOCH", "STEP", "MEAN", "SPREAD", "A DIFFERENCE HAS TO EXCEED"], rows))
    chance = search.chance_by_seeds_alone(len(record["runs"]))
    often = "" if chance is None else f" in about one case of {round(1 / chance)}"
    print(
        "The spread is the standard deviation over the runs. Two single runs differ by more "
        f"than {search.CLEAR:.1f} times it{often} by their seeds alone, with the spread "
        f"measured from {len(record['runs'])} runs. More seeds make that rarer, down to one "
        "case of 22."
    )
    if difference is not None:
        first = search.earliest_clear(record, difference)
        last = record["evaluations"][-1]
        if first is None:
            print(
                f"A difference of {difference:g} does not stand clear of the spread even at "
                f"the end (epoch {last['evaluation']} needs more than "
                f"{cli._fmt_number(search.CLEAR * last['spread'])})."
            )
        else:
            print(
                f"A difference of {difference:g} stands clear of the spread from epoch {first} "
                "on: a cut before that would compare candidates by their seeds."
            )
    for note in record["notes"]:
        print(f"Note: {note}.")
    return 0


def _noise(argv: list[str]) -> int:
    cli = _cli()
    parser = cli.Parser(
        prog="tt sweep noise",
        description="How much runs differ by their seed alone, epoch by epoch: train one "
        "command on several seeds (--seeds), or read runs that exist (--of, --group).",
        epilog="example:\n  tt sweep noise --seeds 3 --metric val/dice -- python train.py",
    )
    parser.add_argument("--seeds", type=int, metavar="N", help="train on seeds 0 to N-1")
    parser.add_argument("--of", nargs="+", metavar="RUN", help="runs that exist")
    parser.add_argument("--same-group", metavar="GROUP", help="every run of this group")
    parser.add_argument("--metric", help="default: [checkpoints] best_metric")
    parser.add_argument("--mode", choices=("min", "max"))
    parser.add_argument("--seed-key", default="seed", help="the config key that sets the seed")
    parser.add_argument("--difference", type=float, help="say from which epoch this much shows")
    parser.add_argument("--as", dest="noise_id", metavar="NAME", help="keep it under this name")
    parser.add_argument(
        "--max-runs", type=_positive_int, metavar="N", help="stop after starting at most N runs"
    )
    parser.add_argument(
        "--max-minutes",
        type=_positive_float,
        metavar="M",
        help="stop starting new runs after M minutes and ask any active run to stop at a step",
    )
    parser.add_argument("--json", action="store_true")
    cli.add_run_arguments(parser)
    args = parser.parse_args(argv)
    metric, _ = _metric(args, ranked=False)
    chosen = [bool(args.seeds), bool(args.of), bool(args.same_group)]
    if sum(chosen) != 1:
        raise SystemExit(
            "tt sweep noise: give one of --seeds N, --of RUN ... or --same-group GROUP"
        )
    noise_id = args.noise_id or f"noise-{_stamp()}"
    if args.seeds:
        if args.seeds < 2:
            raise SystemExit("tt sweep noise: the spread needs two seeds or more")
        command = cli.command_from_args(args, "tt sweep noise")
        requests = cli.build_requests(args, command)
        if len(requests) != 1:
            raise SystemExit("tt sweep noise: give one backend")
        if not require_budget(args.max_runs, args.max_minutes, "tt sweep noise --seeds"):
            return AGENT_REFUSAL_CODE
        try:
            ids = sweeps.run_seeds(
                requests[0],
                Path.cwd(),
                [str(seed) for seed in range(args.seeds)],
                group=args.group or noise_id,
                seed_key=args.seed_key,
                echo=not args.quiet,
                say=_say,
                max_runs=args.max_runs,
                max_minutes=args.max_minutes,
            )
        except LaunchLockedError as exc:
            print(f"tt sweep noise: {exc}", file=sys.stderr)
            return AGENT_REFUSAL_CODE
        except sweeps.BudgetReached as exc:
            print(f"tt sweep noise: {exc}", file=sys.stderr)
            return 2
        except (RuntimeError, sweeps.SweepError) as exc:
            raise SystemExit(f"tt sweep noise: {exc}") from None
        readers = _resolve_runs(ids)
    elif args.of:
        readers = _resolve_runs(args.of)
    else:
        readers = [r for r in list_runs() if r.meta().get("group") == args.same_group]
        readers.sort(key=lambda reader: reader.id)
        if not readers:
            raise SystemExit(f"tt sweep noise: no run is in the group {args.same_group!r}")
    try:
        measured = search.noise(readers, metric)
        measured["config"] = sweeps.redact(readers[0].config())
        record = sweeps.save_noise(noise_id, measured)
    except ValueError as exc:
        raise SystemExit(f"tt sweep noise: {exc}") from None
    code = _show_noise(record, args.difference, args.json)
    if not args.json:
        print(f"Kept as {noise_id}: `tt sweep ... --noise {noise_id}` sets a search against it.")
    return code


def _sweep(args: argparse.Namespace) -> int:
    command = list(args.command)
    if command and command[0] in _ACTIONS:
        action, rest = command[0], command[1:]
        if action == "noise":
            return _noise(rest)
        if action == "report":
            return _report(rest)
        if action == "continue":
            return _continue(rest)
        if action == "ls":
            return _ls(rest)
        assert _parser is not None
        args = _parser.parse_args(rest)
        args.plan = True
    cli = _cli()
    candidates, sampler = _candidates(args)
    cuts = _numbers(args.cuts, "--cuts")
    args.keep_given = _numbers(args.keep, "--keep")
    if not cuts and not args.plan:
        return _queue_grid(args, candidates)
    if not cuts:
        raise SystemExit("tt sweep plan: give the cuts, such as --cuts 2,5")
    metric, mode = _metric(args, ranked=not args.plan)  # a plan ranks nothing
    total = sampler.get("trials") or len(candidates)
    batch = sampler.get("batch") or len(candidates)
    try:
        keep = search.keep_counts(batch, cuts, args.keep_given)
    except ValueError as exc:
        raise SystemExit(f"tt sweep: {exc}") from None
    plan = _plan(args, batch, cuts, keep, metric)
    if args.plan:
        if plan is None:
            raise SystemExit(
                "tt sweep plan: name a finished run of the same script to take the pace from, "
                "with --like RUN (or --noise NAME)"
            )
        _print_plan(plan)
        if total > batch:
            print(
                f"That is one batch of {batch}. Optuna proposes {total} candidates in batches, "
                f"so the whole search is about {total / batch:.1f} times that, with one "
                "confirmation at the end."
            )
        return 0
    command = cli.command_from_args(args, "tt sweep")
    requests = cli.build_requests(args, command)
    if len(requests) != 1:
        raise SystemExit("tt sweep: a search runs on one backend; give one with --backend")
    if args.noise:
        try:
            if sweeps.load(args.noise).get("kind") != "noise":
                raise SystemExit(f"tt sweep: {args.noise} is a search, not a noise measurement")
            args.noise = sweeps.load(args.noise)["id"]
        except LookupError as exc:
            raise SystemExit(f"tt sweep: {exc}") from None
    if not require_budget(args.max_runs, args.max_minutes, "tt sweep"):
        return AGENT_REFUSAL_CODE
    if plan is not None:
        _print_plan(plan)
        print()
    try:
        record = sweeps.create(
            requests[0],
            Path.cwd(),
            sweep_id=args.group or f"sweep-{_stamp()}",
            candidates=candidates,
            metric=metric,
            mode=mode,
            cuts=cuts,
            keep=args.keep_given,
            confirm_seeds=args.confirm_seeds,
            seed_key=args.seed_key,
            audit=args.audit,
            cut_window=args.cut_window or sweeps.DEFAULT_CUT_WINDOW,
            noise=args.noise,
            sampler=sampler,
        )
    except ValueError as exc:
        raise SystemExit(f"tt sweep: {exc}") from None
    _say(f"search {record['id']}: {len(candidates)} candidates, cut at epoch {args.cuts}")
    return _go(
        record["id"],
        args.within,
        args.quiet,
        max_runs=args.max_runs,
        max_minutes=args.max_minutes,
    )


def _queue_grid(args: argparse.Namespace, combos: list[dict[str, str]]) -> int:
    """The sweep without cuts: one queued job for each candidate."""
    from .queue_cli import _run_worker

    cli = _cli()
    if args.cut_window is not None:
        raise SystemExit("tt sweep: --cut-window needs --cuts")
    for name in ("metric", "keep", "within", "noise", "like", "audit"):
        if getattr(args, name):
            raise SystemExit(
                f"tt sweep: --{name} belongs to a search, which needs --cuts (the epochs at "
                "which candidates are compared)"
            )
    command = cli.command_from_args(args, "tt sweep")
    if args.run and not require_budget(args.max_runs, args.max_minutes, "tt sweep --run"):
        return AGENT_REFUSAL_CODE
    group = args.group or f"sweep-{_stamp()}"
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
        return _run_worker(
            0.0,
            None,
            args.quiet,
            max_runs=args.max_runs,
            max_minutes=args.max_minutes,
        )
    return 0


# --- registration -----------------------------------------------------------------------


def register(sub: Any) -> None:
    """Add `sweep` to the top-level subparsers."""
    global _parser
    p = sub.add_parser(
        "sweep",
        help="try several settings: queue one job each, or search with cuts (--cuts)",
        description="Try several settings of one command. Without --cuts: queue one job for "
        "each. With --cuts: train every candidate to the first cut, the best on from their "
        "checkpoints, and the winner again on new seeds. Also: tt sweep noise | plan | report "
        "| continue | ls (each has its own --help).",
        epilog=(
            "examples:\n"
            "  tt sweep --grid lr=1e-3,3e-4 -- python train.py\n"
            "  tt sweep --grid lr=3e-4,1e-3 --cuts 2,5 --metric val/dice --mode max "
            "-- python train.py"
        ),
    )
    _cli().add_run_arguments(p)
    p.add_argument(
        "--grid",
        action="append",
        metavar="KEY=V1,V2",
        help="values to try for KEY, passed as KEY=VALUE after the command; repeatable",
    )
    p.add_argument(
        "--space",
        action="append",
        metavar="KEY=KIND:...",
        help="a range to draw KEY from: float:LOW:HIGH, log:LOW:HIGH, int:LOW:HIGH or "
        "choice:A,B; repeatable. Needs --random N or --sampler optuna",
    )
    p.add_argument("--random", type=int, metavar="N", help="sample N candidates instead of all")
    p.add_argument("--seed", type=int, default=0, help="seed for the sampling")
    p.add_argument("--run", action="store_true", help="without --cuts: start the worker now")
    p.add_argument(
        "--cuts",
        metavar="E1,E2",
        help="epochs at which candidates are compared and the weaker ones stopped; makes the "
        "sweep a search that runs now",
    )
    p.add_argument(
        "--keep",
        metavar="K1,K2",
        help="how many continue after each cut; default: the best third each time",
    )
    p.add_argument(
        "--cut-window",
        type=_positive_int,
        default=None,
        metavar="N",
        help="rank cuts by the mean of each candidate's last N metric values (default 3; "
        "1 ranks on the epoch of the cut alone)",
    )
    p.add_argument("--metric", help="what candidates are judged by; default: best_metric")
    p.add_argument("--mode", choices=("min", "max"), help="default: [checkpoints] mode")
    p.add_argument(
        "--confirm-seeds",
        type=int,
        default=2,
        metavar="N",
        help="train the best candidate again on N new seeds (default 2; 0 for none)",
    )
    p.add_argument("--seed-key", default="seed", help="the config key that sets the seed")
    p.add_argument(
        "--audit",
        type=int,
        default=0,
        metavar="N",
        help="also train on N candidates that the first cut dropped, to see what it cost",
    )
    p.add_argument("--within", metavar="TIME", help="stop when this much time is spent: 3h, 90m")
    p.add_argument(
        "--max-runs", type=_positive_int, metavar="N", help="stop after starting at most N runs"
    )
    p.add_argument(
        "--max-minutes",
        type=_positive_float,
        metavar="M",
        help="stop starting new runs after M minutes and ask any active run to stop at a step",
    )
    p.add_argument("--noise", metavar="NAME", help="a `tt sweep noise` result to judge gaps by")
    p.add_argument("--like", metavar="RUN", help="a finished run to take the pace from")
    p.add_argument("--epochs", type=int, help="the full length of a training, for the plan")
    p.add_argument("--sampler", choices=("optuna",), help="who proposes from the --space")
    p.add_argument("--trials", type=int, metavar="N", help="with optuna: candidates in all")
    p.add_argument("--batch", type=int, metavar="B", help="with optuna: candidates at a time")
    p.add_argument("--plan", action="store_true", help="print the plan and run nothing")
    p.set_defaults(func=_sweep)
    _parser = p
