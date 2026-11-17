"""The `tt` command line. Standard library only, except `tt serve`."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .. import __version__, settings
from .._util import atomic_write_json, json_line, json_safe, now, warn
from ..paths import cache_dir, tt_home
from ..report.common import timing_ms, timing_rows
from ..sdk.config import REDACTED
from ..store import RunReader, find_run, list_runs, validate_run_dir
from ..store.compare import (
    backend_label,
    compare,
    current_backend,
    runs_sharing,
    timing_breakdown,
)
from ..store.control import cancel_stop, request_stop
from ..store.layout import TERMINAL_STATES
from ..store.summary import summarize
from ..store.usage import PARTS, run_usage
from . import envspec
from .supervisor import LaunchRequest, _sdk_path, launch

# --- formatting ------------------------------------------------------------


def _fmt_time(value: float | None) -> str:
    return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M") if value else "-"


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def _fmt_number(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    cells = [[str(c) for c in row] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) for i, h in enumerate(headers)]
    lines = ["  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True))]
    lines.append("  ".join("-" * w for w in widths))
    lines += ["  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in cells]
    return "\n".join(lines)


def _tilde(value: Any) -> str:
    """Text with the home directory written as `~`.

    Output of `tt show` and `tt doctor` gets pasted into bug reports. Written
    this way a path still works in a shell, and does not name the user.
    """
    text = str(value)
    try:
        home = str(Path.home())
    except RuntimeError:  # no home directory can be worked out
        return text
    parts = [re.escape(part) for part in re.split(r"[\\/]+", home) if part]
    if len(Path(home).parts) < 2 or not parts:  # a home such as `/` starts every path
        return text
    # Either kind of slash, as a path may be written with both. Only as a whole
    # directory from its start: `/home/sam` must not match inside
    # `/home/samantha`, nor inside `/mnt/home/sam`.
    pattern = ("" if parts[0].endswith(":") else r"[\\/]+") + r"[\\/]+".join(parts)
    pattern = r"(?<![\w.\-])" + pattern + r"(?![^\\/\s\"':;,)\]])"
    return re.sub(pattern, "~", text, flags=re.IGNORECASE if os.name == "nt" else 0)


def _without_home(value: Any) -> Any:
    """A JSON value with the home directory written as `~` in every string of it."""
    if isinstance(value, str):
        return _tilde(value)
    if isinstance(value, list):
        return [_without_home(item) for item in value]
    if isinstance(value, dict):
        return {
            (_tilde(key) if isinstance(key, str) else key): _without_home(item)
            for key, item in value.items()
        }
    return value


def _resolve(ref: str) -> RunReader:
    try:
        return find_run(ref)
    except LookupError as exc:
        raise SystemExit(f"tt: {exc}") from None


_TRASH = "trash:"


def _resolve_copy(ref: str) -> RunReader:
    """A run in the store, or with `trash:NAME` a copy of one that lies in the trash.

    For commands that only read. A copy in the trash is not a run of the
    store, and nothing may tag, resume, stop or export it from there.
    """
    if not ref.startswith(_TRASH):
        return _resolve(ref)
    from ..store import trash

    try:
        return trash.reader(ref[len(_TRASH) :])
    except LookupError as exc:
        raise SystemExit(f"tt: {exc}") from None


def _column(run_id: str) -> str:
    """A run id cut down to a table heading that still tells two runs apart."""
    if run_id.startswith(_TRASH):
        return _TRASH + run_id.rsplit("-", 1)[-1]
    return run_id[-9:]


# --- run -------------------------------------------------------------------


def _spec_for(args: argparse.Namespace, backend: str | None) -> envspec.EnvSpec:
    if args.env:
        return envspec.from_flag(args.env)
    if backend:
        spec = envspec.for_backend(backend)
        if spec is not None:
            return spec
    return envspec.EnvSpec("current")


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    """The options shared by `tt run`, `tt queue add` and `tt sweep`."""
    parser.add_argument("--backend", help="rocm, directml, cuda or cpu; comma-separate to run each")
    parser.add_argument(
        "-e",
        "--env",
        help="NAME (of `tt env list`, else a pixi environment) | pixi:NAME[@MANIFEST] | "
        "venv:PATH | python:PATH",
    )
    parser.add_argument("--project")
    parser.add_argument("--name")
    parser.add_argument("--group")
    parser.add_argument("--tag", action="append")
    parser.add_argument("--question", help="what this run is trying to find out")
    parser.add_argument("--predict", help="what you expect, written before the result exists")
    parser.add_argument("--baseline", help="run id or name this run should be compared against")
    parser.add_argument(
        "--strict", action="store_true", default=None, help="fail if the backend is unavailable"
    )
    parser.add_argument("--quiet", action="store_true", help="do not echo the command's output")
    parser.add_argument("command", nargs=argparse.REMAINDER)


def command_from_args(args: argparse.Namespace, usage: str) -> list[str]:
    """The command given after `--`."""
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise SystemExit(f"{usage}: give the command after --, e.g. -- python train.py")
    return command


def build_requests(args: argparse.Namespace, command: list[str]) -> list[LaunchRequest]:
    """One launch request per requested backend, sharing a group when there are several."""
    _require_intent(args)
    backends: list[str | None] = (
        [b.strip() for b in args.backend.split(",")] if args.backend else [None]
    )
    group = args.group
    if len(backends) > 1 and not group:
        group = f"backends-{datetime.now().strftime('%m%d-%H%M%S')}"
    requests = []
    for backend in backends:
        spec = _spec_for(args, backend)
        if backend and spec.kind == "current" and not args.env:
            print(
                f"[tt] no environment is configured for backend {backend!r} in "
                "the settings (see tt config path); using the current environment",
                file=sys.stderr,
            )
        requests.append(
            LaunchRequest(
                command=list(command),
                env_spec=spec,
                project=args.project,
                name=args.name,
                group=group,
                tags=list(args.tag or []),
                question=args.question,
                prediction=args.predict,
                baseline=args.baseline,
                backend=backend,
                strict_device=args.strict,
                echo=not args.quiet,
            )
        )
    return requests


def _require_intent(args: argparse.Namespace) -> None:
    """Apply the same project requirements to immediate and queued launches."""
    from .. import settings

    effective = settings.load()
    if effective.get("run.require_question") and not (args.question or "").strip():
        raise SystemExit("tt run: this project requires --question")
    if effective.get("run.require_prediction") and not (args.predict or "").strip():
        raise SystemExit("tt run: this project requires --predict")


def cmd_run(args: argparse.Namespace) -> int:
    _require_intent(args)
    command = command_from_args(args, "tt run")
    worst = 0
    for request in build_requests(args, command):
        spec = request.env_spec
        label = f" backend={request.backend}" if request.backend else ""
        print(f"[tt] launching in {_tilde(spec.label())}{label}", file=sys.stderr, flush=True)
        result = launch(request)
        print(
            f"[tt] run {result.run_id} {result.state} (exit code {result.exit_code})",
            file=sys.stderr,
            flush=True,
        )
        if result.state == "failed":
            worst = result.exit_code or 1
    return worst


def cmd_resume(args: argparse.Namespace) -> int:
    reader = _resolve(args.run)
    # What an imported run recorded was written by someone else. Resuming it
    # would start their command, in their choice of environment and directory.
    if reader.is_imported():
        raise SystemExit(
            f"tt resume: run {reader.id} was imported from a bundle, so it cannot be resumed. "
            "The command, environment and directory it recorded come from another machine "
            "and are never executed here. Start a new run with `tt run` instead."
        )
    launch_info = reader.launch()
    command = launch_info.get("command")
    if not command or not isinstance(command, list):
        raise SystemExit(
            "tt resume: this run was not started with `tt run`, so its command is unknown. "
            f"Rerun your script with TT_RESUME_FROM={reader.id} set."
        )
    if any(REDACTED in str(part) for part in command):
        raise SystemExit(
            f"tt resume: run {reader.id} cannot be relaunched from its record. The original "
            "command carried a credential, which was deliberately not stored: the record "
            f"holds {REDACTED} in its place. Start the run again with `tt run`, and pass the "
            "credential through an environment variable instead of the command line. To "
            "continue this run from its last checkpoint, run the script yourself with "
            f"TT_RESUME_FROM={reader.id} set."
        )
    if launch_info.get("relaunchable") is False:
        raise SystemExit(
            f"tt resume: run {reader.id} cannot be relaunched from its record. It was recorded "
            "with capture.host_details off, so its command, directory and environment were "
            "written without local paths and are not enough to start it again. To continue it "
            "from its last checkpoint, run the script yourself in the same directory and "
            f"environment with TT_RESUME_FROM={reader.id} set."
        )
    if reader.state() == "running":
        raise SystemExit(f"tt resume: run {reader.id} is still running")
    env_dict = launch_info.get("environment") or {"kind": "current"}
    spec = envspec.EnvSpec(**env_dict)
    backend = args.backend or launch_info.get("backend")
    if args.backend:
        spec = envspec.for_backend(args.backend) or spec
    os.chdir(launch_info.get("cwd") or os.getcwd())
    request = LaunchRequest(
        command=command,
        env_spec=spec,
        backend=backend,
        strict_device=bool(launch_info.get("strict_device")),
        resume_dir=reader.paths.root,
        echo=not args.quiet,
    )
    print(f"[tt] resuming {reader.id} in {_tilde(spec.label())}", file=sys.stderr, flush=True)
    result = launch(request)
    print(
        f"[tt] run {result.run_id} {result.state} (exit code {result.exit_code})", file=sys.stderr
    )
    return 0 if result.state != "failed" else (result.exit_code or 1)


def cmd_stop(args: argparse.Namespace) -> int:
    reader = _resolve(args.run)
    if args.cancel:
        cancelled = cancel_stop(reader.paths.stop_file)
        message = "stop request cancelled" if cancelled else "no stop request pending"
        print(f"{message} for {reader.id}")
    else:
        request_stop(reader.paths.stop_file, args.at)
        print(f"{args.at} stop requested for {reader.id}")
        if args.at == "epoch":
            # A script that only calls `run.should_stop()` never sees this request.
            print(
                "  it takes effect when the script next asks at the end of an epoch: the "
                'Trainer does, and a script does with run.should_stop(at="epoch")'
            )
    return 0


# --- inspect ---------------------------------------------------------------


def _headline_metric(reader: RunReader) -> str:
    summary = reader.summary()
    if not summary:
        return "-"
    preferred = [k for k in summary if "loss" in k.lower()] or list(summary)
    key = preferred[0]
    return f"{key}={_fmt_number(summary[key]['last'])}"


def cmd_ls(args: argparse.Namespace) -> int:
    shown = []
    for reader in reversed(list_runs(project=args.project)):
        info = summarize(reader)
        if info["archived"] and not args.all:
            continue
        shown.append((reader, info))
        if len(shown) >= args.limit:
            break
    if args.json:
        print(json.dumps([info for _, info in shown], default=str))
        return 0
    if not shown:
        print(f"no runs in {_tilde(tt_home())}")
        return 0
    rows = [
        [
            info["id"],
            (info["name"] or "-") + (f" @{info['remote']}" if info.get("remote") else ""),
            info["project"] or "-",
            info["state"],
            backend_label(info, short=True),
            info["last_step"] if info["last_step"] is not None else "-",
            _headline_metric(reader),
            _fmt_duration(info["duration_s"]),
            ",".join(f.replace("_", "-") for f in info["flags"]),
        ]
        for reader, info in shown
    ]
    headers = ["ID", "NAME", "PROJECT", "STATE", "BACKEND", "STEPS", "METRIC", "TIME", "FLAGS"]
    print(_table(headers, rows))
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    reader = _resolve(args.run)
    info = summarize(reader)
    if args.json:
        payload = {
            "run": info,
            "config": reader.config(),
            "provenance": reader.provenance(),
            "summary": reader.summary(),
            "timing": timing_breakdown(reader),
            "checkpoints": reader.checkpoints(),
            "artifacts": reader.artifacts(),
            "events": reader.events(),
            "storage": run_usage(reader),
        }
        if not args.local:
            # This output is easy to paste somewhere public. Without --local it
            # has no `local` block (host, user, working directory, interpreter
            # and other local paths), and wherever else the home directory
            # appears, in a script path or a traceback, it is written as `~`.
            if isinstance(payload["provenance"], dict):
                payload["provenance"].pop("local", None)
            payload = _without_home(payload)
        print(json.dumps(json_safe(payload), default=str))
        return 0

    # The text form never prints the `local` block, and writes the home
    # directory as `~` wherever the run recorded it: the run directory, a
    # config value, an event, a failure message.
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        _show_text(reader, info)
    print(_tilde(text.getvalue()), end="")
    return 0


def _show_text(reader: RunReader, info: dict[str, Any]) -> None:
    provenance = reader.provenance()
    backend = current_backend(provenance)
    environment = provenance.get("environment") or {}
    hardware = provenance.get("hardware") or {}
    code = provenance.get("code") or {}
    print(f"{info['id']}  {info['name']}  [{info['state']}]")
    if info["stop_requested"] and info["state"] not in TERMINAL_STATES:
        print(f"  stop pending {info['stop_requested']}")
    elif info["stop_requested"] and info["state"] == "stopped":
        point = "an epoch" if info["stop_requested"] == "epoch" else "a step"
        print(f"  stopped on request (after {point})")
    print(
        f"  project      {info['project']}" + (f"  group {info['group']}" if info["group"] else "")
    )
    print(
        f"  started      {_fmt_time(info['started_at'])}   ran {_fmt_duration(info['duration_s'])}"
    )
    print(f"  directory    {reader.paths.root}")
    if info["question"]:
        print(f"  question     {info['question']}")
    if info["prediction"]:
        print(f"  prediction   {info['prediction']}")
    if info["failure"]:
        failure = info["failure"]
        print(f"  failure      {failure.get('type')}: {failure.get('message')}")

    print("\nbackend")
    print(f"  status       {backend_label(info)}")
    if backend:
        requested = backend.get("requested")
        print(f"  backend      {backend.get('backend')} (requested {requested}, "
              f"selected by {backend.get('selected_by')})")  # fmt: skip
        if backend.get("fallback_from"):
            print(f"  FALLBACK     {backend['fallback_from']} was requested but unavailable")
        print(f"  device       {backend.get('device_name')}")
        print(f"  framework    {backend.get('framework')}")
        caps = backend.get("capabilities") or {}
        shown = [f"{k}={'yes' if v else 'no'}" for k, v in caps.items() if isinstance(v, bool)]
        if shown:
            print(f"  capabilities {' '.join(shown)}")
    else:
        print("  no device registration in this session")

    print("\nprovenance")
    commit = (code.get("commit") or "no commits")[:12]
    print(f"  code         {commit}{' +uncommitted changes' if code.get('dirty') else ''}")
    print(f"  environment  {environment.get('kind')}:{environment.get('name')} "
          f"python {environment.get('python')} [{environment.get('fingerprint')}]")  # fmt: skip
    print(f"  hardware     {hardware.get('gpu')} driver {hardware.get('gpu_driver')} "
          f"[{hardware.get('fingerprint')}]")  # fmt: skip
    for alias, fingerprint in (provenance.get("datasets") or {}).items():
        print(f"  dataset      {alias}: {fingerprint.get('files')} files, "
              f"{fingerprint.get('sha256', '')[:12]}")  # fmt: skip

    config = reader.config()
    if config:
        from ..sdk.config import flatten

        print("\nconfig")
        for key, value in flatten(config).items():
            print(f"  {key} = {value}")

    summary = reader.summary()
    if summary:
        print("\nmetrics")
        rows = [
            [k, _fmt_number(v["last"]), _fmt_number(v.get("min")), _fmt_number(v.get("max")),
             v["count"]]
            for k, v in summary.items()
        ]  # fmt: skip
        print("  " + _table(["key", "last", "min", "max", "points"], rows).replace("\n", "\n  "))

    _show_timings(reader)

    if info["peaks"]:
        from ..probes.metrics import metric_unit

        print("\npeaks")
        for key, value in info["peaks"].items():
            print(f"  {key:<22} {value:9.1f} {metric_unit(key)}".rstrip())

    notable = [e for e in reader.events() if e.get("type") not in ("run_start", "run_end")]
    if notable:
        print("\nevents")
        from itertools import groupby

        groups = [list(group) for _, group in groupby(notable, key=lambda e: e.get("type"))]
        for group in groups[-15:]:
            event = group[-1]
            if len(group) > 1:
                steps = [e["step"] for e in group if e.get("step") is not None]
                span = f", steps {steps[0]}–{steps[-1]}" if steps else ""
                print(f"  {_fmt_time(event.get('t'))}  {event.get('type')} ×{len(group)}{span}")
                continue
            extra = {k: v for k, v in event.items() if k not in ("t", "type")}
            print(f"  {_fmt_time(event.get('t'))}  {event.get('type')}  {extra or ''}")

    checkpoints = reader.checkpoints()
    if checkpoints:
        print("\ncheckpoints")
        for entry in checkpoints:
            print(f"  step {entry['step']:<8} {entry['file']}  {entry['size'] / 1e6:.1f} MB")
    usage = run_usage(reader)
    parts = ", ".join(f"{part} {usage[part] / 1e6:.1f}" for part in PARTS if usage[part] >= 5e4)
    print(f"\nstorage\n  {usage['total'] / 1e6:.1f} MB on disk ({parts})")
    artifacts = reader.artifacts()
    if artifacts:
        print("\nartifacts")
        by_kind: dict[str, list[str]] = {}
        for entry in artifacts:
            by_kind.setdefault(entry.get("kind", "file"), []).append(entry["file"])
        for kind, names in by_kind.items():
            print(f"  {kind:<7} {len(names)} files, latest {names[-1]}")
            for name in names[-5:]:
                print(f"    {name}")


def _print_comparison_cautions(result: dict) -> None:
    cautions = result.get("cautions") or []
    if cautions:
        print("\ncautions")
        for caution in cautions:
            print(f"  {caution['run']} ({caution['section']}): {caution['text']}")


# Where `tt serve` listens unless it is told otherwise.
_DASHBOARD = "http://127.0.0.1:8765"


def _runs_sharing(args: argparse.Namespace) -> tuple[list[RunReader], dict[str, Any]]:
    """The run that was named, and the newest runs that share `--same` with it."""
    if len(args.runs) != 1:
        raise SystemExit("tt compare: --same takes one run and finds the others")
    reference = _resolve(args.runs[0])
    fields = [field.strip() for field in args.same.split(",") if field.strip()]
    if not fields:
        raise SystemExit("tt compare: --same needs at least one field")
    others = [
        reader
        for reader in reversed(list_runs())
        if reader.id != reference.id and not reader.annotations()["archived"]
    ]
    try:
        found = runs_sharing(reference, others, fields)
    except ValueError as exc:
        raise SystemExit(f"tt compare: {exc}") from None
    if not found:
        raise SystemExit(
            f"tt compare: no other run recorded the same {', '.join(fields)} as {reference.id}"
        )
    shown = found[: max(1, args.limit)]
    matched = {"reference": reference.id, "same": fields, "found": len(found), "shown": len(shown)}
    return [reference, *shown], matched


def cmd_compare(args: argparse.Namespace) -> int:
    matched = None
    # Callers that build the arguments themselves need not know of `--same`.
    if getattr(args, "same", None):
        readers, matched = _runs_sharing(args)
    else:
        readers = [_resolve_copy(ref) for ref in args.runs]
        if len(readers) < 2:
            raise SystemExit("tt compare: give at least two runs, or one run and --same")
    result = compare(readers)
    if matched:
        result["matched"] = matched
    if args.json:
        print(json.dumps(json_safe(result), default=str))
        return 0
    if matched:
        fields, found, shown = ", ".join(matched["same"]), matched["found"], matched["shown"]
        cut = f"; the {shown} newest are shown (-n for more)" if shown < found else ""
        print(f"{found} other run(s) recorded the same {fields} as {matched['reference']}{cut}")
    ids = [_column(r["id"]) for r in result["runs"]]
    changed = ", ".join(result["what_changed"]) or "nothing recorded"
    print(f"what differs: {changed}\n")
    _print_comparison_cautions(result)
    rows = [["state", *[r["state"] for r in result["runs"]]]]
    if any(r["id"].startswith(_TRASH) for r in result["runs"]):
        # Two copies of one run agree on almost everything; how far each got is what tells
        # them apart.
        rows += [["steps", *[_fmt_number(r["last_step"]) for r in result["runs"]]]]
    rows += [["backend", *[backend_label(r, short=True) for r in result["runs"]]]]
    rows += [["time", *[_fmt_duration(r["duration_s"]) for r in result["runs"]]]]
    print(_table(["", *ids], rows))
    differing = [row for row in result["config"] if row["differs"]]
    if differing:
        print("\nconfig differences")
        print(_table(["key", *ids], [[r["key"], *[_fmt_number(v) for v in r["values"]]]
                                     for r in differing]))  # fmt: skip
    for section, rows_ in result["provenance"].items():
        differing = [row for row in rows_ if row["differs"]]
        if differing:
            print(f"\n{section} differences")
            print(_table(["key", *ids], [[r["key"], *[_fmt_number(v) for v in r["values"]]]
                                         for r in differing]))  # fmt: skip
    if result["metrics"]:
        print("\nmetrics (last value)")
        rows = [
            [m["key"], *[_fmt_number(v["last"]) if v else "-" for v in m["values"]]]
            for m in result["metrics"]
        ]
        print(_table(["key", *ids], rows))
    _print_timings(readers)
    if matched:
        # The Compare page draws the same set, one line for each run on every metric.
        runs = ",".join(r["id"] for r in result["runs"])
        print(f"\nplots of these runs: `tt serve`, then {_DASHBOARD}/#/compare?runs={runs}")
    return 0


def _show_timings(reader: RunReader) -> None:
    """The step time of one run: a block for each backend it ran on, never a blend."""
    timing = timing_breakdown(reader)
    for segment in timing.get("segments", []):
        profiled, plain = segment["profiled_steps"], segment["unprofiled_steps"]
        if not profiled and not plain:
            continue
        where = segment.get("backend") or "an unverified backend"
        on = f" on {where}" if timing["mixed_backends"] else ""
        print(f"\nstep time{on} (mean of {profiled} profiled steps)")
        if profiled:
            total = segment["total"] or 1e-12
            parts = [
                ("data", segment["data"]),
                *segment["phases"].items(),
                ("other", segment["other"]),
            ]
            for name, seconds in parts:
                print(f"  {name:<10} {seconds * 1000:9.2f} ms  {100 * seconds / total:5.1f}%")
            note = "" if segment["synced"] else "   (not synchronised: no backend registered)"
            print(f"  {'total':<10} {total * 1000:9.2f} ms{note}")
        if plain:
            wall = segment["step_time_unprofiled"] * 1000
            print(f"  {'wall time':<10} {wall:9.2f} ms  per step over {plain} other steps,")
            print(f"  {'':<10} {'':>12}  with no synchronisation added")


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] if limit <= 3 else f"{text[: limit - 3]}..."


def _fit_timing_table(
    headers: list[str], rows: list[list[str]], max_width: int = 100
) -> tuple[list[str], list[list[str]]]:
    """Keep pivoted timing tables within `max_width` columns for up to four runs."""
    n_data = len(headers) - 1
    if n_data <= 0 or n_data > 4:
        return headers, rows
    budget = max_width - 2 * n_data
    label_need = max([len(headers[0]), *(len(r[0]) for r in rows)])
    data_needs = [
        max([len(headers[i]), *(len(r[i]) for r in rows)]) for i in range(1, len(headers))
    ]
    if label_need + sum(data_needs) <= budget:
        return headers, rows
    label_reserve = min(label_need, 18)
    col_cap = max(8, (budget - label_reserve) // n_data)
    actual_data = sum(min(need, col_cap) for need in data_needs)
    label_cap = max(1, min(label_need, budget - actual_data))
    fitted_headers = [_truncate(headers[0], label_cap)] + [
        _truncate(h, col_cap) for h in headers[1:]
    ]
    fitted_rows = [
        [_truncate(r[0], label_cap), *[_truncate(c, col_cap) for c in r[1:]]] for r in rows
    ]
    return fitted_headers, fitted_rows


def _print_timings(readers: list[RunReader]) -> None:
    timings = timing_rows(readers)
    if not timings:
        return
    names = sorted({p for _, t in timings for p in t["phases"]})
    headings: list[str] = []
    seen: dict[str, int] = {}
    for label, t in timings:
        short = label.split(" ", 1)[0]
        backend = t.get("backend") or "unverified"
        base = f"{short}/{backend}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        headings.append(base if count == 1 else f"{base}#{count}")
    rows = [
        ["data", *[timing_ms(t["data"]) for _, t in timings]],
        *[[name, *[timing_ms(t["phases"].get(name)) for _, t in timings]] for name in names],
        ["other", *[timing_ms(t["other"]) for _, t in timings]],
        ["profiled total", *[timing_ms(t["total"]) for _, t in timings]],
        ["profiled steps", *[str(t["profiled_steps"]) for _, t in timings]],
        ["synced", *["yes" if t["synced"] else "no" for _, t in timings]],
        ["unprofiled steps", *[str(t["unprofiled_steps"]) for _, t in timings]],
        ["unprofiled wall", *[timing_ms(t["step_time_unprofiled"]) for _, t in timings]],
    ]
    headers, rows = _fit_timing_table(["phase", *headings], rows)
    print("\nstep time (ms): profiled phases use added synchronisation when available;")
    print("unprofiled wall time has no added synchronisation")
    print(_table(headers, rows))


def cmd_validate(args: argparse.Namespace) -> int:
    reader = _resolve(args.run)
    problems = validate_run_dir(reader.paths.root, require_instrumented=False)
    if problems:
        print(f"{reader.id}: {len(problems)} problem(s)")
        for problem in problems:
            print(f"  {problem}")
        return 1
    print(f"{reader.id}: valid")
    return 0


# --- manage ----------------------------------------------------------------


def _in_use_hint(exc: OSError) -> str:
    # Windows does not rename a directory while any program has a file in it open.
    if os.name == "nt" and isinstance(exc, PermissionError):
        return " (a program, perhaps the dashboard, has one of its files open)"
    return ""


def cmd_rm(args: argparse.Namespace) -> int:
    from ..store import trash

    for ref in args.runs:
        reader = _resolve(ref)
        if reader.state() == "running":
            print(f"{reader.id}: still running; stop it first", file=sys.stderr)
            return 1
        try:
            slot = trash.move_to_trash(reader.paths.root, "rm")
        except OSError as exc:
            print(f"tt rm: {reader.id} was not moved: {exc}{_in_use_hint(exc)}", file=sys.stderr)
            return 1
        print(f"moved {reader.id} to {slot.parent}; `tt restore {slot.name}` brings it back")
    return 0


def _kept_for(days: float) -> str:
    if days <= 0:
        return "due: the next `tt gc --apply` deletes it"
    return "less than a day" if days < 1 else f"{days:.0f} day" + ("" if round(days) == 1 else "s")


def _list_trash(args: argparse.Namespace) -> int:
    from ..store import trash

    found = trash.entries()
    keep, at = settings.load().section("gc")["trash_days"], now()
    for entry in found:
        entry["days_left"] = max(0.0, keep - (at - entry["trashed_at"]) / 86400.0)
    if args.json:
        print(json.dumps(found))
        return 0
    if not found:
        print(f"the trash in {_tilde(tt_home())} is empty")
        return 0
    rows = [
        [
            entry["name"],
            (entry["run_name"] or "-") if entry["restorable"] else "(not a run directory)",
            entry["project"] or "-",
            _fmt_time(entry["trashed_at"]),
            trash.REASONS.get(entry["why"], "not recorded"),
            _kept_for(entry["days_left"]),
        ]
        for entry in found
    ]
    print(_table(["NAME", "RUN", "PROJECT", "IN THE TRASH SINCE", "WHY", "KEPT FOR"], rows))
    print("\n`tt restore NAME` brings one back. `tt compare RUN trash:NAME` reads one where it is.")
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    from ..store import trash

    if not args.runs:
        return _list_trash(args)
    done: list[dict[str, Any]] = []
    code = 0
    for ref in args.runs:
        try:
            result = trash.restore(ref, force=args.force, allow_changed=args.allow_changed)
        except trash.TrashChanged as exc:
            print(f"tt restore: {exc}", file=sys.stderr)
            for change in exc.changes[:20]:
                print(f"  {change}", file=sys.stderr)
            code = 1
            break
        except (LookupError, ValueError, RuntimeError, OSError) as exc:
            print(f"tt restore: {exc}{_in_use_hint(exc)}", file=sys.stderr)
            code = 1
            break
        done.append(result)
        if args.json:
            continue
        run_id = result["run_id"]
        if result["verified"]:
            checked = "its record is as it was when it went there"
        elif result["verified"] is None:
            checked = "no seal was taken when it went there, so its files were not checked"
        else:
            count = len(result["changed"])
            checked = f"restored as it is now: {count} file(s) of its record changed there"
        print(f"restored {run_id} from the trash; {checked}")
        if result["replaced"]:
            print(
                f"the copy of {run_id} that was in the store is in the trash as "
                f"{result['replaced']}"
            )
    if args.json:
        print(json.dumps(done))
    return code


def cmd_tag(args: argparse.Namespace) -> int:
    reader = _resolve(args.run)
    record: dict[str, Any] = {"t": now()}
    if args.add:
        record["add_tags"] = args.add
    if args.remove:
        record["remove_tags"] = args.remove
    if args.note is not None:
        record["note"] = args.note
    if args.archive:
        record["archived"] = True
    if args.unarchive:
        record["archived"] = False
    if len(record) == 1:
        raise SystemExit("tt tag: nothing to change")
    with open(reader.paths.annotations, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json_line(record) + "\n")
    print(json.dumps(reader.annotations()))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from ..store.bundle import export_run

    reader = _resolve(args.run)
    # Said on stderr, so that standard output stays the path of the bundle alone.
    if args.include_patch and (reader.paths.artifacts_dir / "dirty.patch").is_file():
        warn(
            "--include-patch adds artifacts/dirty.patch, the uncommitted diff taken when the "
            "run started. It can hold anything that was in the working tree, including "
            "secrets in files not yet committed. Read it before you share the bundle."
        )
    if args.keep_local:
        warn(
            "--keep-local preserves this machine's user, host and local paths. "
            "Package names still need --include-packages. Keep it for your own backups."
        )
    path = export_run(
        reader,
        Path(args.output) if args.output else None,
        include_checkpoints=args.checkpoints,
        include_patch=args.include_patch,
        keep_local=args.keep_local,
        include_logs=args.include_logs,
        include_packages=args.include_packages,
    )
    print(path)
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    from ..store.bundle import import_run

    try:
        reader = import_run(Path(args.bundle), force=args.force)
    except (ValueError, FileExistsError, OSError) as exc:
        raise SystemExit(f"tt import: {exc}") from None
    print(f"imported {reader.id}")
    replaced = next(
        (e.get("replaced") for e in reversed(reader.events()) if e.get("type") == "imported"),
        None,
    )
    if replaced:
        print(
            f"the copy of {reader.id} that was in the store is in the trash as {replaced}; "
            "`tt gc` deletes it once it has been there longer than `trash_days`"
        )
    return 0


# --- doctor ----------------------------------------------------------------


# Long enough for a slow backend to train the small smoke model; short enough
# that a hung GPU ends as a FAIL rather than a stalled command.
SMOKE_TIMEOUT_S = 180


def _smoke(
    backend: str, spec: envspec.EnvSpec, probe_compile: bool, timeout: float = SMOKE_TIMEOUT_S
) -> dict[str, Any]:
    from .._util import kill_process_tree, own_process_group

    command = [envspec.default_python(), "-m", "training_tracker.torch.smoke", "--backend", backend]
    if probe_compile:
        command.append("--probe-compile")
    env = dict(os.environ)
    env["TT_HOME"] = str(tt_home().resolve())
    try:
        argv, env = envspec.build(spec, command, env)
    except (FileNotFoundError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}
    env["PYTHONPATH"] = os.pathsep.join(p for p in (_sdk_path(), env.get("PYTHONPATH", "")) if p)
    executable = shutil.which(argv[0], path=env.get("PATH") or env.get("Path"))
    if executable:
        argv[0] = executable
    started = time.perf_counter()
    try:
        proc = subprocess.Popen(
            argv,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **own_process_group(),
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except BaseException:
            # A time limit, or Ctrl+C: the child has a group of its own, so it
            # hears neither. Nothing it started may be left holding the device.
            kill_process_tree(proc)
            proc.communicate()
            raise
        result = subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr)
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": f"timed out after {timeout:g} s; the device may have hung "
            "(raise the limit with --smoke-timeout on a slow machine)",
            "seconds": round(time.perf_counter() - started, 1),
            "environment": spec.label(),
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    for line in reversed(result.stdout.strip().splitlines()):
        try:
            payload = json.loads(line)
            break
        except ValueError:
            continue
    else:
        tail = (result.stderr or result.stdout).strip().splitlines()[-5:]
        payload = {"ok": False, "error": f"exit code {result.returncode}: " + " | ".join(tail)}
    payload["seconds"] = round(time.perf_counter() - started, 1)
    payload["environment"] = spec.label()
    return payload


def cmd_doctor(args: argparse.Namespace) -> int:
    from ..probes import probe_candidates, sample_once
    from ..probes.hardware import system_info
    from ..probes.metrics import metric_unit

    print(f"reapoch {__version__}")
    print(f"  store        {_tilde(tt_home())}")
    print(f"  store source {settings.load().store_source()}")
    print("  config       tt config path")
    hardware = system_info(refresh=True)
    print("\nhardware")
    for key in ("gpu", "gpu_driver", "gpu_vram_mb", "cpu", "cpu_threads", "ram_gb", "os_name",
                "fingerprint"):  # fmt: skip
        if hardware.get(key) is not None:
            print(f"  {key:<12} {hardware[key]}")
    probes = probe_candidates()
    print("\ntelemetry probes")
    try:
        time.sleep(0.3)
        for probe in probes:
            active = probe.available()
            keys = sorted(probe.sample(os.getpid())) if active else []
            print(f"  {probe.name:<16} {'active' if active else 'unavailable'}")
            print(f"    keys         {', '.join(keys) or 'none read'}")
            selection = getattr(probe, "selection_rule", None)
            index = getattr(probe, "adapter_index", getattr(probe, "device_index", None))
            if selection:
                print(
                    f"    selection    {selection}"
                    + (f" (index {index})" if index is not None else "")
                )
        print("  merged reading (vendor sensors: NVML when active; Windows counters win)")
        for key, value in sorted(sample_once(probes, os.getpid()).items()):
            print(f"  {key:<24} {value:10.1f} {metric_unit(key)}".rstrip())
    finally:
        for probe in probes:
            probe.close()

    configured = envspec.configured_backends()
    print("\nbackends")
    if configured:
        for name, spec in configured.items():
            print(f"  {name:<10} {_tilde(spec.label())}")
    else:
        print("  none configured; add [backends.environments] to the machine config")
    override = os.environ.get("HSA_OVERRIDE_GFX_VERSION")
    if override:
        print(
            f"  WARNING      HSA_OVERRIDE_GFX_VERSION={override} is set. It makes ROCm run code "
            "built for another GPU;\n               on a card that code does not fit, the GPU "
            "can hang, and a GPU that drives the\n               display freezes the desktop."
        )

    if not args.smoke:
        return 0
    if args.backend:
        wanted = [b.strip() for b in args.backend.split(",")]
    else:
        wanted = list(configured)
    if not wanted:
        raise SystemExit("tt doctor --smoke: no backend configured and none given with --backend")
    print("\nsmoke test")
    failed = 0
    for backend in wanted:
        spec = envspec.from_flag(args.env) if args.env else configured.get(backend)
        spec = spec or envspec.EnvSpec("current")
        result = _smoke(backend, spec, args.probe_compile, args.smoke_timeout)
        ok = bool(result.get("ok"))
        failed += not ok
        print(f"  {backend:<10} {'PASS' if ok else 'FAIL'}  {result.get('torch', '')}  "
              f"{result.get('device_name') or ''}  ({result.get('seconds', '?')} s, "
              f"{_tilde(result.get('environment'))})")  # fmt: skip
        if result.get("error"):
            print(f"             {_tilde(result['error'])}")
        for message in result.get("warnings") or []:
            if message != result.get("error"):
                print(f"             WARNING {message}")
        for name, check in (result.get("checks") or {}).items():
            print(f"             {'ok  ' if check['ok'] else 'FAIL'} {name}: {check['detail']}")
        caps = result.get("capabilities") or {}
        shown = [f"{k}={'yes' if v else 'no'}" for k, v in caps.items() if isinstance(v, bool)]
        if shown:
            print(f"             capabilities: {' '.join(shown)}")
        amp = result.get("amp") or {}
        if amp.get("supported") and amp.get("speedup"):
            speedup = amp["speedup"]
            if speedup >= 1.1:
                verdict = "worth enabling"
            elif speedup > 0.9:
                verdict = "no real gain"
            else:
                verdict = "slower than full precision; leave it off"
            print(
                f"             mixed precision: {speedup:.2f}x the speed of fp32 "
                f"({amp['fp32_ms']} ms vs {amp['amp_ms']} ms per step): {verdict}"
            )
        elif amp:
            print(f"             mixed precision: not available ({amp.get('reason')})")
        try:
            atomic_write_json(cache_dir() / f"smoke-{backend}.json", {**result, "t": now()})
        except OSError:
            pass
    return 1 if failed else 0


def cmd_home(args: argparse.Namespace) -> int:
    if args.path:
        print(tt_home())
    else:
        print(f"{_tilde(tt_home())} (source: {settings.load().store_source()})")
    return 0


# --- server and reports (optional pieces, imported on use) -------------------


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        from ..server.app import serve
    except ImportError as exc:
        # This project is not published on a package index, so the message must
        # not name one: a package of the same name there would not be this code.
        raise SystemExit(
            f"tt serve needs fastapi and uvicorn, which are not installed here: {exc}\n"
            "Install them from a clone of this repository, in its top directory:\n"
            '    pip install -e ".[server]"\n'
            "or start the dashboard with `pixi run serve`, whose environment already has them."
        ) from None
    return serve(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        allow_actions=args.allow_actions,
    )


def cmd_reindex(args: argparse.Namespace) -> int:
    from ..server.indexer import Indexer

    indexer = Indexer()
    count = indexer.rebuild()
    indexer.close()
    print(f"reindexed {count} run(s) into {indexer.db_path}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from ..report import write_report

    readers = [_resolve(ref) for ref in args.runs]
    html_path, md_path = write_report(readers, Path(args.output) if args.output else None)
    print(html_path)
    print(md_path)
    return 0


def cmd_log_entry(args: argparse.Namespace) -> int:
    from ..report import write_log_entry

    reader = _resolve(args.run)
    baseline = _resolve(args.baseline) if args.baseline else None
    path = write_log_entry(reader, baseline, Path(args.output) if args.output else None)
    print(path)
    return 0


# --- argument parsing ------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tt", description="Local-first training tracker")
    parser.add_argument("--version", action="version", version=f"tt {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run a training command under supervision")
    add_run_arguments(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("resume", help="relaunch a run from its latest checkpoint")
    p.add_argument("run")
    p.add_argument("--backend", help="resume on a different backend")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser("stop", help="ask a run to stop gracefully")
    p.add_argument("run")
    stop_mode = p.add_mutually_exclusive_group()
    stop_mode.add_argument("--at", choices=("step", "epoch"), default="step")
    stop_mode.add_argument("--cancel", action="store_true", help="withdraw a pending request")
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser("ls", help="list runs, newest first")
    p.add_argument("--project")
    p.add_argument("-n", "--limit", type=int, default=20)
    p.add_argument("--all", action="store_true", help="include archived runs")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ls)

    p = sub.add_parser("show", help="show one run")
    p.add_argument("run", nargs="?", default="latest")
    p.add_argument("--json", action="store_true")
    p.add_argument(
        "--local",
        action="store_true",
        help="with --json, print the record as stored: with the `local` block of the "
        "provenance (host, user, working directory, interpreter and other local paths) and "
        "with the home directory spelled out. Without it the block is left out and the home "
        "directory is written as ~",
    )
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("compare", help="compare two or more runs")
    p.add_argument(
        "runs", nargs="+", help="runs to compare; trash:NAME is a copy that lies in the trash"
    )
    p.add_argument(
        "--same",
        metavar="FIELDS",
        help="give one run, and compare it with every run that recorded the same in these "
        "fields, separated by commas: project, group, config, code, data, environment, "
        "hardware, backend, or config.KEY for one config key. What then differs is what "
        "was varied",
    )
    p.add_argument(
        "-n",
        "--limit",
        type=int,
        default=6,
        help="with --same: how many other runs at most, newest first (default 6)",
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("validate", help="check a run directory against the format")
    p.add_argument("run", nargs="?", default="latest")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("rm", help="move runs to the trash folder")
    p.add_argument("runs", nargs="+")
    p.set_defaults(func=cmd_rm)

    p = sub.add_parser(
        "restore", help="bring runs back from the trash; with no run, list what is in it"
    )
    p.add_argument(
        "runs",
        nargs="*",
        help="a name from the list, a unique part of one, or a unique run name",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="swap with a run of the same id that is in the store; that copy goes to the trash",
    )
    p.add_argument(
        "--allow-changed",
        action="store_true",
        help="restore a run whose record changed while it was in the trash",
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_restore)

    p = sub.add_parser("tag", help="edit tags, note and archive flag")
    p.add_argument("run")
    p.add_argument("--add", action="append")
    p.add_argument("--remove", action="append")
    p.add_argument("--note")
    p.add_argument("--archive", action="store_true")
    p.add_argument("--unarchive", action="store_true")
    p.set_defaults(func=cmd_tag)

    p = sub.add_parser(
        "export",
        help="write a bundle of a run for sharing; `tt export --help` says what it holds",
        description=(
            "Write a zip of one run. By default the bundle is made for sharing. It leaves out "
            "checkpoints, learned analysis dictionaries, recorded activations, stdout.log, "
            "stderr.log and the uncommitted diff. From the run's "
            "records it drops the `local` block of provenance.json, recorded environment "
            "variables that hold a path, the working directory, the host name, process ids, "
            "the stderr tail of a failure and the command line kept with a relaunch event. It "
            "replaces credential values in recorded command lines with <redacted>, "
            "cuts absolute paths in the recorded command down to their last component, keeps "
            "only the kind and name of the environment, and shares the current note and tags "
            "without their history. Then, in every text file, it replaces this machine's user "
            "name (if it has three or more characters), host name, home directory and store "
            "path with <redacted>. Binary files are not searched. Installed packages become "
            "a count unless --include-packages is given. Config values, metrics, events "
            "and artifacts are otherwise exported as "
            "they were recorded, so read through a bundle before you publish it."
        ),
    )
    p.add_argument("run")
    p.add_argument("-o", "--output")
    p.add_argument(
        "--checkpoints",
        action="store_true",
        help="include checkpoints, learned analysis dictionaries and recorded activations; "
        "they can retain training information and are copied without being searched",
    )
    p.add_argument(
        "--include-packages",
        action="store_true",
        help="include installed package names and versions, which can name private packages",
    )
    p.add_argument(
        "--include-logs",
        action="store_true",
        help="include stdout.log and stderr.log. Output and tracebacks are full of local "
        "paths; only the names and directories listed above are replaced in them",
    )
    p.add_argument(
        "--include-patch",
        action="store_true",
        help="include artifacts/dirty.patch, the uncommitted diff taken at launch. It can hold "
        "anything that was in the working tree, including secrets in files not yet committed",
    )
    p.add_argument(
        "--keep-local",
        action="store_true",
        help="preserve user name, host name and local paths. Package lists still need "
        "--include-packages. Does not add the logs, the diff or checkpoints",
    )
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("import", help="add a bundle to the local store")
    p.add_argument("bundle")
    p.add_argument(
        "--force",
        action="store_true",
        help="replace a run of the same id that is in the store already; "
        "the replaced copy goes to the trash",
    )
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("doctor", help="show hardware, probes and backends; --smoke tests them")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="train a small model on each backend's device, the GPU included, and compare "
        "the numbers with the CPU",
    )
    p.add_argument("--backend", help="backend(s) to smoke test; default is every configured one")
    p.add_argument(
        "--smoke-timeout",
        type=float,
        default=SMOKE_TIMEOUT_S,
        metavar="SECONDS",
        help=f"time limit per backend before it counts as hung (default {SMOKE_TIMEOUT_S})",
    )
    p.add_argument("-e", "--env", help="environment to smoke test in, overriding the config")
    p.add_argument("--probe-compile", action="store_true", help="also test torch.compile")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("home", help="print the store location")
    p.add_argument(
        "--path", action="store_true", help="print the full path and nothing else, for scripts"
    )
    p.set_defaults(func=cmd_home)

    p = sub.add_parser("serve", help="start the local dashboard")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    # A flag only, on purpose: no settings file and no environment variable can
    # turn it on, so nothing that arrives with a project can.
    p.add_argument(
        "--allow-actions",
        action="store_true",
        help="let the dashboard create environments and start their interpreters. Off by "
        "default, and refused together with a --host that is not this machine",
    )
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("reindex", help="rebuild the index database from run directories")
    p.set_defaults(func=cmd_reindex)

    p = sub.add_parser("report", help="write a self-contained HTML and Markdown report")
    p.add_argument("runs", nargs="+")
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser(
        "log-entry",
        help="draft an experiment-log entry for a run",
        description="Write a draft of an experiment-log entry for a run as a Markdown file, "
        "and print the file's path. A file that is there already is never replaced.",
    )
    p.add_argument("run", nargs="?", default="latest", help="default: the latest run")
    p.add_argument("--baseline", metavar="RUN", help="a run to set the entry's numbers against")
    p.add_argument(
        "-o",
        "--output",
        help="a file ending in .md, or a directory; default: docs/log/ in the working directory",
    )
    p.set_defaults(func=cmd_log_entry)

    # `tt queue`, `tt sweep`, `tt promote`, `tt models`, `tt env` and `tt project` live in
    # their own modules.
    from . import (
        config_cli,
        env_cli,
        gc_cli,
        project_cli,
        queue_cli,
        registry_cli,
        remote_cli,
        storage_cli,
        sweep_cli,
        trace_cli,
    )

    config_cli.register(sub)
    env_cli.register(sub)
    gc_cli.register(sub)
    storage_cli.register(sub)
    project_cli.register(sub)
    queue_cli.register(sub)
    sweep_cli.register(sub)
    registry_cli.register(sub)
    trace_cli.register(sub)
    remote_cli.register(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
