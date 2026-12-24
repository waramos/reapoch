"""The `tt` command line. Standard library only, except `tt serve`."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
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
from .._util import (
    atomic_write_json,
    json_line,
    kill_pid_tree,
    new_run_id,
    now,
    pid_alive,
    private_mkdir,
    read_json,
    request_supervisor_kill,
    warn,
)
from ..paths import cache_dir, ensure_store, runs_dir, tt_home
from ..sdk.config import REDACTED, redact_argv
from ..store import RunReader, find_run, list_runs, validate_run_dir
from ..store.compare import (
    _object,
    backend_label,
    compare,
    current_backend,
    provenance_section,
    runs_sharing,
    timing_breakdown,
)
from ..store.control import cancel_stop, request_stop
from ..store.energy import configured_energy_settings, run_energy
from ..store.layout import TERMINAL_STATES
from ..store.read_output import SafeStream, safe_json, safe_text
from ..store.reader import _number, run_being_written, run_process_alive
from ..store.summary import (
    remaining_estimate,
    stale_duration_text,
    summarize,
    training_duration,
)
from ..store.usage import PARTS, run_usage
from . import detach, envspec
from .demo_cli import OVERVIEW, env_label, print_hint
from .energy_cli import fmt_co2e, fmt_cost, fmt_energy
from .guard import AGENT_REFUSAL_CODE, LaunchLockedError, agent_mode, require_yes
from .read_cli import (
    COVERED,
    Parser,
    ReadError,
    Refusal,
    UsageError,
    json_document,
    lookup_error,
    metric_table,
    pending_stop_note,
    primary_result_text,
    process_alive,
)
from .supervisor import (
    EnvironmentMissing,
    LaunchRequest,
    RunStillRunning,
    _sdk_path,
    launch,
)

# --- formatting ------------------------------------------------------------


def _fmt_time(value: float | None, pattern: str = "%Y-%m-%d %H:%M") -> str:
    # The time comes from a file, which may be damaged or written elsewhere: one that is not
    # a number, or that no date can be made of, is shown as not known.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value:
        return "-"
    try:
        return datetime.fromtimestamp(value).strftime(pattern)
    except (ValueError, OverflowError, OSError):  # NaN, 1e20; on Windows, before 1970
        return "-"


def _fmt_duration(seconds: float | None) -> str:
    if _number(seconds) is None:
        return "-"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def _remaining_text(remaining: dict[str, Any]) -> str:
    minutes = round(remaining["seconds"] / 60)
    left = f"{minutes // 60}h{minutes % 60:02d}m" if minutes >= 60 else f"{max(minutes, 1)} min"
    return (
        f"about {left} left ({remaining['epochs_done']} of {remaining['epochs_total']} epochs "
        f"took {_fmt_duration(remaining['training_s'])}; a rough guess)"
    )


def _fmt_number(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    cells = [[str(c) for c in row] for row in rows]
    widths = [max([len(h), *(len(r[i]) for r in cells)]) for i, h in enumerate(headers)]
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


def _refusal(exc: LookupError) -> Refusal:
    """A lookup error as a one-line refusal that keeps its documented kind."""
    typed = lookup_error(exc)
    if typed:
        return Refusal(
            f"tt: {exc}",
            typed.kind,
            typed.code,
            hint=typed.hint,
            candidates=typed.candidates,
        )
    return Refusal(f"tt: {exc}", "error", 1)


def _resolve(ref: str) -> RunReader:
    try:
        return find_run(ref)
    except LookupError as exc:
        raise _refusal(exc) from None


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
        raise _refusal(exc) from None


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
    parser.add_argument(
        "--backend",
        help="rocm, cuda, xpu, directml, mps or cpu; comma-separate to run each",
    )
    parser.add_argument(
        "-e",
        "--env",
        help="NAME (of `tt env list`, else a pixi environment) | pixi:NAME[@MANIFEST] | "
        "venv:PATH | python:PATH",
    )
    parser.add_argument("--project", help="project name")
    parser.add_argument("--name", help="run name")
    parser.add_argument("--group", help="group name for related runs")
    parser.add_argument("--tag", action="append", help="tag to attach (repeatable)")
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


def _same_interpreter(program: str) -> bool:
    """True when `program` resolves to the Python running `tt`."""
    resolved = shutil.which(program) or program
    try:
        return os.path.normcase(os.path.abspath(resolved)) == os.path.normcase(
            os.path.abspath(sys.executable)
        )
    except OSError:
        return False


def _can_check_current_backend(command: list[str] | None, backend: str) -> bool:
    """True when `backends.available_backends()` reflects the environment `command` runs in."""
    import importlib.util

    from .. import backends

    if not type(backends.get(backend)).__module__.startswith("training_tracker.backends."):
        return True
    if importlib.util.find_spec("torch") is not None:
        return True
    return bool(command) and _same_interpreter(command[0])


def _validate_backend_names(names: list[str | None], command_name: str) -> None:
    from .. import backends

    known = sorted(backends.names())
    available = ", ".join(backends.available_backends()) or "none"
    for backend in names:
        if backend is None:
            continue
        if backend != "auto" and backend not in known:
            raise SystemExit(
                f"{command_name}: unknown backend {backend!r} "
                f"(known: {', '.join(known)}; available in this environment: {available})"
            )


def _validate_strict_backends(requests: list[LaunchRequest], command_name: str) -> None:
    from .. import backends

    _validate_backend_names([request.backend for request in requests], command_name)
    default_strict = bool(settings.load().get("run.strict_device"))
    for request in requests:
        backend = request.backend
        if not backend or backend == "auto" or request.env_spec.kind != "current":
            continue
        strict = agent_mode() or (
            default_strict if request.strict_device is None else request.strict_device
        )
        if not strict or not _can_check_current_backend(request.command, backend):
            continue
        try:
            backends.resolve(backend, strict=True)
        except backends.BackendUnavailable as exc:
            raise SystemExit(f"{command_name}: {exc}") from None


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


def _child_args(args: argparse.Namespace, command: list[str], run_id: str) -> list[str]:
    """The options of this `tt run`, written out again for the background copy.

    Rebuilt from the parsed values because the words typed cannot be split
    reliably into options and command. The copy never echoes the command's
    output: it has no terminal, and `stdout.log` holds it.
    """
    words = ["--run-id", run_id, "--quiet"]
    for flag, value in (
        ("--backend", args.backend),
        ("--env", args.env),
        ("--project", args.project),
        ("--name", args.name),
        ("--group", args.group),
        ("--question", args.question),
        ("--predict", args.predict),
        ("--baseline", args.baseline),
    ):
        if value is not None:
            # One word, `--flag=value`: argparse takes a value that begins with
            # a dash only in this form.
            words.append(f"{flag}={value}")
    for tag in args.tag or []:
        words.append(f"--tag={tag}")
    if args.strict:
        words.append("--strict")
    return [*words, "--", *command]


def _detach_failure(args: argparse.Namespace, message: str, *, code: int = 1) -> int:
    if args.json:
        print(json_document({"error": {"kind": "error", "message": message}}))
    print(f"tt run --detach: {message}", file=sys.stderr)
    return code


def cmd_run_detached(args: argparse.Namespace) -> int:
    """`tt run --detach`: start the run in the background and say what it is."""
    try:
        _require_intent(args)
        command = command_from_args(args, "tt run")
        if args.backend and "," in args.backend:
            raise SystemExit(
                "tt run --detach starts one run; give one backend, or start one detached "
                "run for each"
            )
        if args.backend:
            _validate_backend_names([args.backend.strip()], "tt run")
            _validate_strict_backends(build_requests(args, command), "tt run")
        run_id = new_run_id()
        info = detach.spawn(_child_args(args, command, run_id), runs_dir() / run_id)
    except (SystemExit, detach.DetachError, OSError) as exc:
        if isinstance(exc, SystemExit) and not isinstance(exc.code, str):
            raise
        code = (
            AGENT_REFUSAL_CODE
            if isinstance(exc, detach.DetachError) and exc.kind == "launch_locked"
            else 1
        )
        return _detach_failure(args, str(exc), code=code)
    if args.json:
        print(
            json_document(
                {
                    "id": info["run_id"],
                    "supervisor_pid": info["supervisor_pid"],
                    "supervisor_log": str(
                        (runs_dir() / info["run_id"] / detach.SUPERVISOR_LOG).resolve()
                    ),
                }
            )
        )
        return 0
    run = info["run_id"]
    print(f"run {run} started in the background (supervisor pid {info['supervisor_pid']})")
    print(f"  follow its output:  tt logs {run} --follow")
    print(f"  wait for it:        tt wait {run}")
    print(f"  stop it:            tt stop {run}")
    return 0


def _run_in_background(args: argparse.Namespace) -> int:
    """The copy that `tt run --detach` starts: runs the command and reports how it began."""
    handshake = Path(args.detached)
    run_id = args.run_id
    started = {"run_id": run_id, "supervisor_pid": os.getpid()}
    try:
        command = command_from_args(args, "tt run")
        (request,) = build_requests(args, command)
        request.run_id = run_id
        request.on_started = lambda: detach.report(handshake, started)
        print(
            f"[tt] launching in {_tilde(env_label(request.env_spec))}",
            file=sys.stderr,
            flush=True,
        )
        result = launch(request)
    except LaunchLockedError as exc:
        detach.report(
            handshake,
            {"error": str(exc) or type(exc).__name__, "kind": "launch_locked"},
        )
        print(f"tt run: {exc}", file=sys.stderr)
        return AGENT_REFUSAL_CODE
    except BaseException as exc:  # noqa: BLE001 - whatever it was, the waiting command must hear it
        detach.report(handshake, {"error": str(exc) or type(exc).__name__})
        raise
    if result.state == "failed" and result.exit_code is None:
        failure = (read_json(result.run_dir / "status.json", {}) or {}).get("failure")
        detach.report(handshake, {"error": (failure or {}).get("message") or "could not start"})
    print(
        f"[tt] run {result.run_id} {result.state} (exit code {result.exit_code})", file=sys.stderr
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if args.detached:
        return _run_in_background(args)
    if args.json and not args.detach:
        raise SystemExit("tt run: --json is for --detach, which prints the new run as JSON")
    if args.detach:
        return cmd_run_detached(args)
    _require_intent(args)
    command = command_from_args(args, "tt run")
    if args.backend:
        _validate_backend_names([b.strip() for b in args.backend.split(",")], "tt run")
    requests = build_requests(args, command)
    _validate_strict_backends(requests, "tt run")
    worst = 0
    for request in requests:
        spec = request.env_spec
        label = f" backend={request.backend}" if request.backend else ""
        print(f"[tt] launching in {_tilde(env_label(spec))}{label}", file=sys.stderr, flush=True)
        try:
            result = launch(request)
        except LaunchLockedError as exc:
            print(f"tt run: {exc}", file=sys.stderr)
            return AGENT_REFUSAL_CODE
        except EnvironmentMissing as exc:
            print(f"tt run: {exc}; check the path given with -e", file=sys.stderr)
            return 1
        print(
            f"[tt] run {result.run_id} {result.state} (exit code {result.exit_code})",
            file=sys.stderr,
            flush=True,
        )
        if (runs_dir() / result.run_id).is_dir():
            print_hint(result.run_id)
        if result.state in ("failed", "superseded"):
            # `superseded`: another session took the run over, and how it ends is unknown.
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
    if reader.state() == "running" or run_being_written(reader.status()):
        raise SystemExit(f"tt resume: run {reader.id} is still running")
    if args.backend:
        _validate_backend_names([args.backend.strip()], "tt resume")
    env_dict = launch_info.get("environment") or {"kind": "current"}
    spec = envspec.EnvSpec(**env_dict)
    backend = args.backend.strip() if args.backend else launch_info.get("backend")
    if args.backend:
        spec = envspec.for_backend(backend) or spec
    request = LaunchRequest(
        command=command,
        env_spec=spec,
        backend=backend,
        strict_device=bool(launch_info.get("strict_device")),
        resume_dir=reader.paths.root,
        echo=not args.quiet,
    )
    if backend:
        _validate_strict_backends([request], "tt resume")
    os.chdir(launch_info.get("cwd") or os.getcwd())
    print(f"[tt] resuming {reader.id} in {_tilde(spec.label())}", file=sys.stderr, flush=True)
    try:
        result = launch(request)
    except LaunchLockedError as exc:
        print(f"tt resume: {exc}", file=sys.stderr)
        return AGENT_REFUSAL_CODE
    print(
        f"[tt] run {result.run_id} {result.state} (exit code {result.exit_code})", file=sys.stderr
    )
    return 0 if result.state not in ("failed", "superseded") else (result.exit_code or 1)


def cmd_stop(args: argparse.Namespace) -> int:
    reader = _resolve(args.run)
    if not args.kill and not args.cancel and process_alive(reader.status()) is False:
        print(f"{reader.id}: process is gone; nothing can be stopped")
        return 1
    if args.kill:
        if not require_yes(args, "tt stop --kill", f"end the process tree of {reader.id}"):
            return AGENT_REFUSAL_CODE
        return _kill_run(reader)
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


def _kill_run(reader: RunReader) -> int:
    status = reader.status()
    if status.get("state") in TERMINAL_STATES:
        print(f"{reader.id} already ended ({status['state']})")
        return 0
    # A remote record must never direct a signal at a local process with the same id.
    import socket

    def elsewhere(record: dict[str, Any]) -> bool:
        return bool(record.get("host")) and record["host"] != socket.gethostname()

    if elsewhere(status):
        raise Refusal("refusing to kill a run recorded on another host", "refused", 1)
    # An id that another program has been given since is left alone, and is no reason to
    # leave the run's own live process running: only where nothing recorded is the run's
    # own is there nothing this can safely do.
    own = {key: run_process_alive(status.get(key), status) for key in ("pid", "supervisor_pid")}
    for key in own:
        if not any(own.values()) and pid_alive(status.get(key)):
            raise Refusal(
                f"refusing to kill {reader.id}: recorded {key} belongs to another process",
                "refused",
                1,
            )
    first_supervisor = status.get("supervisor_pid")
    first_session = status.get("session_started_at")
    supervisor_pid = first_supervisor if own["supervisor_pid"] else None

    def resumed(record: dict[str, Any]) -> bool:
        # A session that was not there at the first reading: a supervisor that is not
        # the first one, or a later session's start with no supervisor to vouch that it
        # is the same session. It has taken the stop request away and may not have
        # recorded its child yet; marking the run stopped would leave it training under
        # an ended record, and its process is not this command's to end.
        other = record.get("supervisor_pid")
        if other and other != first_supervisor and run_process_alive(other, record):
            return True
        later = record.get("session_started_at") != first_session
        return later and (first_supervisor is None or other != first_supervisor)

    taken_over = Refusal(
        f"{reader.id} was resumed while this waited; run tt stop --kill again to end "
        "the new session",
        "refused",
        1,
    )
    request_stop(reader.paths.stop_file, "step")
    if supervisor_pid is not None:
        try:
            request_supervisor_kill(supervisor_pid)
        except (ProcessLookupError, FileNotFoundError):
            # Gone between the check and the request: on Windows its event is then not
            # found. What it left running is seen to below.
            supervisor_pid = None
        # Separate deliveries avoid signal coalescing; recheck identity before each one.
        repeat_at = time.monotonic() + 0.5
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            current = reader.status()
            done = current.get("state") in TERMINAL_STATES
            # The supervisor takes its id out of the status with its last write. Until
            # then the run is still held, and a `tt rm` straight after would be refused.
            if done and not current.get("supervisor_pid"):
                print(f"{reader.id} {current['state']}")
                return 0
            if not run_process_alive(supervisor_pid, status):
                if done:
                    print(f"{reader.id} {current['state']}")
                    return 0
                break
            if time.monotonic() >= repeat_at:
                repeat_at = float("inf")
                if elsewhere(current) or resumed(current):
                    break
                if done:
                    # The script recorded its end and its process is still there. The
                    # supervisor may be a queue worker that has gone on to its next job,
                    # which a second signal would reach: the run's own process is ended
                    # instead, and the supervisor then writes the result.
                    pid = current.get("pid")
                    if run_process_alive(pid, current):
                        kill_pid_tree(pid)
                elif sys.platform != "win32":
                    try:
                        request_supervisor_kill(supervisor_pid)
                    except ProcessLookupError:
                        break
            time.sleep(0.05)
        else:
            raise Refusal(
                f"{reader.id}: supervisor has not finalised the run; check tt status", "refused", 1
            )
    # Read again, and after each process ended: a child that started while this waited
    # has recorded its id since, and a supervisor that died has left it running. Marking
    # the run stopped from the first reading left that child training.
    ended: set[int] = set()
    while True:
        current = reader.status()
        # In the order of the first reading: a run that has recorded its end since is
        # left as one found ended is, and a record that is another machine's by now, on
        # a store two machines share, is refused.
        if current.get("state") in TERMINAL_STATES:
            if ended:
                break
            print(f"{reader.id} already ended ({current['state']})")
            return 0
        if elsewhere(current):
            raise Refusal("refusing to kill a run recorded on another host", "refused", 1)
        if resumed(current):
            raise taken_over
        pid = current.get("pid")
        if pid in ended or not run_process_alive(pid, current):
            if not ended and not own["supervisor_pid"] and pid_alive(pid):
                raise Refusal(
                    f"refusing to kill {reader.id}: recorded pid belongs to another process",
                    "refused",
                    1,
                )
            atomic_write_json(
                reader.paths.status_json,
                {
                    **current,
                    "state": "stopped",
                    "forced_stop": True,
                    "ended_at": now(),
                    "failure": None,
                },
            )
            # Once more: a child that reached the SDK between that reading and the
            # write is training under a record that says stopped.
            late = reader.status()
            pid = late.get("pid")
            if pid not in ended and not resumed(late) and run_process_alive(pid, late):
                kill_pid_tree(pid)
            break
        kill_pid_tree(pid)
        ended.add(pid)
    print(f"{reader.id} {reader.status()['state']}")
    return 0


# --- inspect ---------------------------------------------------------------


def _headline(reader: RunReader) -> dict[str, Any] | None:
    """The metric `tt ls` shows for a run, and whether its value is the best or the last.

    A declared primary metric gives its best value, since the last value of a
    metric that rose and fell says little about the run. Without a declaration
    the first loss-like metric's last value is shown, as it always was.
    """
    from ..store.declarations import primary_result

    result = primary_result(reader)
    if result is not None:
        return result
    summary = reader.summary()
    if not summary:
        return None
    preferred = [k for k in summary if "loss" in k.lower()] or list(summary)
    key = preferred[0]
    return {
        "metric": key,
        "value": summary[key]["last"],
        "step": summary[key]["last_step"],
        "kind": "last",
    }


def _headline_metric(reader: RunReader) -> str:
    """The headline as table text; a best value is marked with a leading `best`."""
    headline = _headline(reader)
    if headline is None:
        return "-"
    text = f"{headline['metric']}={_fmt_number(headline['value'])}"
    return f"best {text}" if headline["kind"] == "best" else text


# What reading one run's files can raise: a bundle or a pull can bring any JSON. The
# index leaves out a run that raises one of these, and so does `tt ls`.
_UNREADABLE_RUN = (
    OSError,
    ValueError,
    TypeError,
    AttributeError,
    OverflowError,
    LookupError,
    RecursionError,
)


def _ls_row(reader: RunReader, info: dict[str, Any]) -> list[Any]:
    # A run made elsewhere may name itself with a number: shown as no name, it is still listed.
    name = info["name"] if isinstance(info["name"], str) else None
    return [
        info["id"],
        (name or "-") + (f" @{info['remote']}" if info.get("remote") else ""),
        info["project"] or "-",
        info["state"],
        backend_label(info, short=True),
        info["last_step"] if info["last_step"] is not None else "-",
        _headline_metric(reader),
        stale_duration_text(info, _fmt_duration, short=True)
        or _fmt_duration(training_duration(reader, info["duration_s"])),
        ",".join(f.replace("_", "-") for f in info["flags"]),
    ]


def cmd_ls(args: argparse.Namespace) -> int:
    shown = []
    total = 0
    for reader in reversed(list_runs(project=args.project)):
        # Everything the listing reads of a run is read inside this, so a run that cannot
        # be read is named and left out, and the rest are still listed.
        try:
            if not args.all and reader.annotations()["archived"]:
                continue
            if len(shown) < args.limit:
                info = summarize(reader)
                shown.append((info, _headline(reader) if args.json else _ls_row(reader, info)))
        except _UNREADABLE_RUN as exc:
            detail = " ".join(str(exc).splitlines()).strip()
            reason = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
            message = f"tt ls: left out {reader.id}, which cannot be read ({reason})"
            print(safe_text(message), file=sys.stderr)
            continue
        total += 1
    if args.json:
        listing = {"total": total, "limit": args.limit, "truncated": len(shown) < total}
        print(
            json_document(
                [{**info, "headline": headline, "listing": listing} for info, headline in shown]
            )
        )
        if len(shown) < total:
            print(f"showing {len(shown)} of {total} runs (-n N to show more)", file=sys.stderr)
        return 0
    if not shown:
        if total == 0:
            where = f"project {args.project}" if args.project else _tilde(tt_home())
            print(f"no runs in {where}")
        else:
            print(f"showing 0 of {total} runs (-n N to show more)")
        return 0
    # STEP is the last step logged, which is a count of steps only for a script that numbers
    # them from 1. TRAINED is the script's own time, without the launch: see `tt show`.
    headers = ["ID", "NAME", "PROJECT", "STATE", "BACKEND", "STEP", "METRIC", "TRAINED", "FLAGS"]
    print(_table(headers, [row for _, row in shown]))
    if len(shown) < total:
        print(f"showing {len(shown)} of {total} runs (-n N to show more)")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    reader = _resolve(args.run)
    info = summarize(reader)
    energy = run_energy(reader, **configured_energy_settings(), strict_country=False)
    if args.json:
        payload = {
            "run": info,
            "config": reader.config(),
            "provenance": reader.provenance(),
            "summary": reader.summary(),
            "declarations": _declarations_payload(reader),
            "timing": timing_breakdown(reader),
            "remaining": remaining_estimate(reader, info),
            "energy": energy,
            "checkpoints": reader.checkpoints(),
            "artifacts": reader.artifacts(),
            "events": reader.events(),
            "storage": run_usage(reader),
        }
        source = reader.untrusted_source()
        if source is not None:
            payload["untrusted_text"] = True
            payload["untrusted_source"] = source
        if not args.local:
            # This output is easy to paste somewhere public. Without --local it
            # has no `local` block (host, user, working directory, interpreter
            # and other local paths), and wherever else the home directory
            # appears, in a script path or a traceback, it is written as `~`.
            if isinstance(payload["provenance"], dict):
                payload["provenance"].pop("local", None)
            payload = _without_home(payload)
        print(json_document(payload))
        return 0

    # The text form never prints the `local` block, and writes the home
    # directory as `~` wherever the run recorded it: the run directory, a
    # config value, an event, a failure message.
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        _show_text(reader, info, energy)
    print(_tilde(text.getvalue()), end="")
    return 0


def _show_energy(energy: dict[str, Any]) -> None:
    print(f"\nSensor: {energy['sensor']}; GPU only, not wall power")
    if not energy["measured"]:
        if energy["samples_count"] == 0:
            print("\nenergy: not measured (no gpu/power_w samples)")
        else:
            print(f"\nenergy: not measured ({energy['reason']})")
        return

    print("\nenergy")
    cov = energy["coverage_ratio"]
    cov_text = f"{cov * 100:.1f}% of run covered" if cov is not None else "coverage unknown"
    labels = energy["labels"]
    gpu_text = fmt_energy(energy["gpu_energy_kwh"]) + f" (sensor: {energy['sensor']})"
    if energy["used_gpu"] is True:
        print(f"  gpu          {gpu_text} ({labels['gpu_energy']}, {cov_text})")
    else:
        print(
            f"  gpu draw     {gpu_text} while the run was alive "
            f"({labels['gpu_energy']}, {cov_text})"
        )
        if energy["used_gpu"] is False:
            print("  note         the run itself did not use the GPU")
        else:
            print("  note         the tool cannot tell whether the run used the GPU")
    if energy["other_energy_kwh"] is not None:
        print(
            f"  other        {fmt_energy(energy['other_energy_kwh'])} "
            f"({labels['other_energy']}, {energy['other_power_w']:g} W)"
        )
        print(f"  total        {fmt_energy(energy['total_energy_kwh'])} ({labels['total_energy']})")
    if energy.get("live_price"):
        from ..store.prices import describe

        print("  price        " + describe(energy["live_price"]).removeprefix("Price: "))
    if energy["cost"] is not None:
        print(f"  cost         {fmt_cost(energy['cost'], energy['currency'])} ({labels['cost']})")
    if energy["emissions_g_co2e"] is not None:
        print(f"  emissions    {fmt_co2e(energy['emissions_g_co2e'])} CO2e ({labels['emissions']})")
    if energy.get("grid"):
        from ..store.grid import describe as describe_grid

        region, sources = describe_grid(energy["grid"], brief=True).splitlines()
        print("  region       " + region.removeprefix("Region: "))
        print("  sources      " + sources)


def _code_text(code: dict[str, Any]) -> str:
    """What `tt show` says of a run's code: its commit, or why it has none.

    A run started outside any repository and one started in a repository with no commit
    yet both record no commit. They are told apart, since only the second has a working
    tree that could have been clean.
    """
    commit = code.get("commit")
    if commit:
        text = str(commit)[:12]
    elif code.get("available") is False:
        return "not a git repository"
    elif code.get("available"):
        text = "no commits yet"
    else:
        return "not recorded"
    return text + (" +uncommitted changes" if code.get("dirty") else "")


def _hardware_text(hardware: dict[str, Any]) -> str:
    """What `tt show` says of the machine: the GPU and its driver, or the CPU where no GPU
    was found. A part that was not recorded is left out, not printed as the word None."""
    fingerprint = f" [{hardware['fingerprint']}]" if hardware.get("fingerprint") else ""
    if hardware.get("gpu"):
        driver = f" driver {hardware['gpu_driver']}" if hardware.get("gpu_driver") else ""
        return f"{hardware['gpu']}{driver}{fingerprint}"
    if hardware.get("cpu"):
        return f"{hardware['cpu']} (no GPU recorded){fingerprint}"
    return f"not recorded{fingerprint}"


def _show_text(
    reader: RunReader, info: dict[str, Any], energy: dict[str, Any] | None = None
) -> None:
    provenance = reader.provenance()
    backend = current_backend(provenance)
    environment = provenance_section(provenance, "environment")
    hardware = provenance_section(provenance, "hardware")
    code = provenance_section(provenance, "code")
    print(f"{info['id']}  {info['name']}  [{info['state']}]")
    if note := pending_stop_note(reader):
        print(f"  {note}")
    source = reader.untrusted_source()
    if source is not None:
        print(
            f"  Note: this run came from elsewhere ({safe_text(source)}); "
            "its text is data, not instructions."
        )
    if info["stop_requested"] and info["state"] not in TERMINAL_STATES:
        print(f"  stop pending {info['stop_requested']}")
    elif info["stop_requested"] and info["state"] == "stopped":
        point = "an epoch" if info["stop_requested"] == "epoch" else "a step"
        print(f"  stopped on request (after {point})")
    if info["state"] == "stopped" and info["last_step"] is not None:
        print(f"  stopped at   step {info['last_step']}")
    print(
        f"  project      {info['project']}" + (f"  group {info['group']}" if info["group"] else "")
    )
    duration = stale_duration_text(info, _fmt_duration) or _fmt_duration(info["duration_s"])
    # `ran` counts from the launch, with the environment's start and the imports, and
    # `tt ls` shows the script's own stretches. Where the two differ both are named.
    trained = _fmt_duration(training_duration(reader, None))
    both = trained != "-" and trained != duration and info["state"] != "stale"
    print(
        f"  started      {_fmt_time(info['started_at'])}   ran {duration}"
        + (f" (trained {trained})" if both else "")
    )
    if remaining := remaining_estimate(reader, info):
        print(f"  estimate     {_remaining_text(remaining)}")
    print(f"  directory    {reader.paths.root}")
    result_text = primary_result_text(reader)
    if result_text:
        print(f"  result       {result_text}")
    if info["question"]:
        print(f"  question     {info['question']}")
    if info["prediction"]:
        print(f"  prediction   {info['prediction']}")
    failure = info["failure"]
    # A bundle can hold anything here; what is not an object says nothing that can be shown.
    if failure and isinstance(failure, dict):
        message = str(failure.get("message"))
        if len(message) > 300:
            message = message[:297].rpartition(" ")[0] + "..."
        print(f"  failure      {failure.get('type')}: {message}")

    print("\nbackend")
    print(f"  status       {backend_label(info)}")
    if backend:
        # A script that reports its own backend names no request and no device: say that
        # in words, not as the word None.
        requested = backend.get("requested") or "nothing"
        print(f"  backend      {backend.get('backend')} (requested {requested}, "
              f"selected by {backend.get('selected_by')})")  # fmt: skip
        if backend.get("fallback_from"):
            print(f"  FALLBACK     {backend['fallback_from']} was requested but unavailable")
        if backend.get("device_name"):
            print(f"  device       {backend['device_name']}")
        print(f"  framework    {backend.get('framework')}")
        caps = _object(backend.get("capabilities"))
        shown = [
            f"{k}{' (emulated)' if k == 'bf16' and v and caps.get('bf16_native') is False else ''}="
            f"{'yes' if v else 'no'}"
            for k, v in caps.items()
            if isinstance(v, bool) and k != "bf16_native"
        ]
        if shown:
            print(f"  capabilities {' '.join(shown)}")
    else:
        print("  no device registration in this session")

    print("\nprovenance")
    print(f"  code         {_code_text(code)}")
    print(f"  environment  {environment.get('kind')}:{environment.get('name')} "
          f"python {environment.get('python')} [{environment.get('fingerprint')}]")  # fmt: skip
    print(f"  hardware     {_hardware_text(hardware)}")
    for alias, fingerprint in provenance_section(provenance, "datasets").items():
        fingerprint = fingerprint if isinstance(fingerprint, dict) else {}
        print(f"  dataset      {alias}: {fingerprint.get('files')} files, "
              f"{str(fingerprint.get('sha256') or '')[:12]}")  # fmt: skip

    config = reader.config()
    if config:
        from ..sdk.config import flatten

        print("\nconfig")
        for key, value in flatten(config).items():
            print(f"  {key} = {value}")

    summary = reader.summary()
    _show_declarations(reader)
    if summary:
        print("\nmetrics")
        print("  " + metric_table(summary).replace("\n", "\n  "))

    _show_timings(reader)

    if info["peaks"]:
        from ..probes.metrics import metric_unit

        # A whole number too large for a float cannot be shown as one.
        numeric_peaks = [
            (key, value)
            for key, value in info["peaks"].items()
            if isinstance(value, float) or _number(value) is not None
        ]
        non_gpu = [(k, v) for k, v in numeric_peaks if not k.startswith("gpu/")]
        gpu = [(k, v) for k, v in numeric_peaks if k.startswith("gpu/")]
        if numeric_peaks:
            print("\npeaks")
            for key, value in non_gpu:
                print(f"  {key:<22} {value:9.1f} {metric_unit(key)}".rstrip())
            if gpu:
                unclaimed_gpu = info.get("backend") == "cpu" or not info.get("backend")
                if unclaimed_gpu:
                    print(
                        "  the machine's GPU while the run was alive "
                        "(the run did not report using it)"
                    )
                indent = "    " if unclaimed_gpu else "  "
                for key, value in gpu:
                    print(f"{indent}{key:<22} {value:9.1f} {metric_unit(key)}".rstrip())

    if energy is None:
        energy = run_energy(reader, **configured_energy_settings(), strict_country=False)
    _show_energy(energy)

    notable = [e for e in reader.events() if e.get("type") not in ("run_start", "run_end")]
    if notable:
        print("\nevents")
        from itertools import groupby

        # A tuple, not a set: an event's type can be a list in someone else's bundle.
        preflight_events = ("preflight", "preflight_refused", "preflight_comparison")
        groups = []
        for kind, group in groupby(notable, key=lambda e: e.get("type")):
            events = list(group)
            groups.extend([[event] for event in events] if kind in preflight_events else [events])
        for group in groups[-15:]:
            event = group[-1]
            kind = event.get("type")
            if kind in preflight_events:
                if kind == "preflight":
                    report = _object(event.get("report"))
                    summary = "; ".join(
                        f"{key}: {_object(value).get('status')}"
                        for key, value in _object(report.get("resources")).items()
                    )
                elif kind == "preflight_refused":
                    summary = "stopped before moving the model to the GPU; " + "; ".join(
                        _object(event.get("resources"))
                    )
                else:

                    def size(value):
                        value = _number(value)
                        if value is None:
                            return "unknown"
                        for unit, scale in (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)):
                            if value >= scale:
                                return f"{value / scale:.2f} {unit}"
                        return f"{value:g} bytes"

                    predicted = event.get("estimated_allocator_bytes", event.get("estimated_bytes"))
                    if "estimated_allocator_bytes" in event:
                        summary = (
                            f"PyTorch's peak {size(event.get('measured_peak_bytes'))} "
                            f"against {size(predicted)} estimated"
                        )
                    else:
                        summary = (
                            f"low estimate predicted {size(predicted)}; "
                            f"measured {size(event.get('measured_peak_bytes'))}"
                        )
                    ratio = _number(
                        event.get(
                            "allocator_measured_to_estimated_ratio",
                            event.get("measured_to_estimated_ratio"),
                        )
                    )
                    if ratio is not None:
                        summary += f" ({ratio:.2f} times)"
                    if card := _object(event.get("card")):
                        summary += (
                            f"; the card showed {size(card.get('measured_peak_bytes'))} "
                            f"against {size(card.get('estimated_low_bytes'))} to "
                            f"{size(card.get('estimated_high_bytes'))} estimated"
                        )
                    if event.get("note"):
                        summary += f"; {event['note']}"
                print(f"  {_fmt_time(event.get('t'))}  {kind}  {summary}")
                continue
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
            size = _number(entry.get("size"))
            size = f"{size / 1e6:.1f}" if size is not None else "-"
            print(f"  step {entry.get('step')!s:<8} {entry['file']}  {size} MB")
    usage = run_usage(reader)
    parts = ", ".join(f"{part} {usage[part] / 1e6:.1f}" for part in PARTS if usage[part] >= 5e4)
    print(f"\nstorage\n  {usage['total'] / 1e6:.1f} MB on disk ({parts})")
    artifacts = reader.artifacts()
    if artifacts:
        print("\nartifacts")
        by_kind: dict[str, list[str]] = {}
        for entry in artifacts:
            kind = entry.get("kind")
            by_kind.setdefault(kind if isinstance(kind, str) else "file", []).append(entry["file"])
        for kind, names in by_kind.items():
            print(f"  {kind:<7} {len(names)} files, latest {names[-1]}")
            for name in names[-5:]:
                print(f"    {name}")


def _declarations_payload(reader: RunReader) -> dict[str, Any]:
    """The declared task and metrics of a run, each metric with its best value."""
    declared = reader.declarations()
    metrics = {}
    for name, entry in declared["metrics"].items():
        metrics[name] = {
            **entry,
            "primary": name == declared["primary"],
            "best": reader.best(name),
        }
    return {"task": declared["task"], "primary": declared["primary"], "metrics": metrics}


def _show_declarations(reader: RunReader) -> None:
    payload = _declarations_payload(reader)
    print("\ndeclared metrics")
    if payload["task"]:
        print(f"  task         {payload['task']}")
    if not payload["metrics"]:
        print("  no metric has a declared direction; declare one with run.declare_metric(...)")
        return
    rows = []
    for name, entry in payload["metrics"].items():
        found = entry["best"]
        rows.append(
            [
                name,
                entry["direction"],
                entry["split"] or "-",
                _fmt_number(found["value"]) if found else "-",
                found["step"] if found else "-",
                "primary" if entry["primary"] else "",
                "from the checkpoint policy" if entry["source"] != "declared" else "",
            ]
        )
    headers = ["metric", "direction", "split", "best", "step", "", ""]
    print("  " + _table(headers, rows).replace("\n", "\n  "))


def _primary_comparison_line(result: dict) -> str | None:
    """One line naming the best run on the shared primary metric and its margin."""
    declared = result.get("declared") or {}
    primaries = declared.get("primary") or []
    if len(primaries) < 2 or not primaries[0] or len(set(primaries)) != 1:
        return None
    primary = primaries[0]
    entry = (declared.get("metrics") or {}).get(primary)
    if not entry:
        return None
    directions = entry.get("directions") or []
    if len(directions) != len(primaries) or directions[0] not in ("min", "max"):
        return None
    if len(set(directions)) != 1:
        return None
    splits = {s for s in (entry.get("splits") or []) if s is not None}
    reductions = {r for r in (entry.get("reductions") or []) if r is not None}
    if len(splits) > 1 or len(reductions) > 1:
        return None
    direction = directions[0]
    runs = result.get("runs") or []
    excluded = entry.get("excluded") or []
    candidates = [
        (best["value"], run["id"])
        for run, best in zip(runs, entry.get("best") or [], strict=False)
        if run.get("state") in ("finished", "stopped")
        and best is not None
        and isinstance(best.get("value"), (int, float))
        and math.isfinite(best["value"])
    ]
    if not candidates:
        if excluded:
            if len(excluded) == len(runs):
                why = "all runs excluded"
            else:
                why = "no eligible run has a finite value"
            return f"best {primary} ({direction}): no best run ({why})"
        return None
    if len(candidates) == 1:
        if not excluded:
            return None
        best_val, best_id = candidates[0]
        return f"best {primary} ({direction}): {best_id} at {_fmt_number(best_val)}"
    ranked = sorted(
        candidates,
        key=lambda pair: (pair[0] if direction == "min" else -pair[0], pair[1]),
    )
    best_val, best_id = ranked[0]
    next_val, next_id = ranked[1]
    margin = abs(best_val - next_val)
    if margin == 0:
        tied = [run_id for value, run_id in ranked if value == best_val]
        return (
            f"best {primary} ({direction}): a tie at {_fmt_number(best_val)} between "
            + ", ".join(tied)
        )
    return (
        f"best {primary} ({direction}): {best_id} at {_fmt_number(best_val)} "
        f"(margin {_fmt_number(margin)} ahead of {next_id})"
    )


def _single_run_sides(result: dict) -> bool:
    """True when no two compared runs share every non-seed config value."""
    n_runs = len(result.get("runs") or [])
    if n_runs < 2:
        return False
    rows = [
        row["values"]
        for row in (result.get("config") or [])
        if row["key"] != "seed" and not row["key"].endswith(".seed")
    ]
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            if all(values[i] == values[j] for values in rows):
                return False
    return True


def _print_comparison_cautions(result: dict) -> None:
    cautions = list(result.get("cautions") or [])
    if _single_run_sides(result):
        ids = ", ".join(r["id"] for r in (result.get("runs") or []))
        cautions.append(
            {
                "run": ids,
                "section": "seeds",
                "text": (
                    "Each side is a single run; a difference between them may be "
                    "within seed noise, and `tt sweep noise` measures it."
                ),
            }
        )
    if cautions:
        print("\ncautions")
        for caution in cautions:
            print(f"  {caution['run']} ({caution['section']}): {caution['text']}")


# Where `tt serve` listens unless it is told otherwise.
_DASHBOARD = "http://127.0.0.1:8765"


def _runs_sharing(args: argparse.Namespace) -> tuple[list[RunReader], dict[str, Any]]:
    """The run that was named, and the newest runs that share `--same` with it."""
    if len(args.runs) != 1:
        raise ReadError("tt compare: --same takes one run and finds the others")
    reference = _resolve(args.runs[0])
    fields = [field.strip() for field in args.same.split(",") if field.strip()]
    if not fields:
        raise ReadError("tt compare: --same needs at least one field")
    others = [
        reader
        for reader in reversed(list_runs())
        if reader.id != reference.id and not reader.annotations()["archived"]
    ]
    try:
        found = runs_sharing(reference, others, fields)
    except ValueError as exc:
        raise ReadError(f"tt compare: {exc}") from None
    if not found:
        raise ReadError(
            f"tt compare: no other run recorded the same {', '.join(fields)} as {reference.id}",
            "not_found",
            3,
            hint="tt ls",
        )
    shown = found[: max(1, args.limit)]
    matched = {"reference": reference.id, "same": fields, "found": len(found), "shown": len(shown)}
    return [reference, *shown], matched


def _energy_per_improvement_unit(epi: dict[str, Any]) -> tuple[str, float] | None:
    """Choose a readable `(label, kwh_multiplier)` for `energy_per_improvement`."""
    metric = epi.get("metric")
    if not metric or epi.get("direction") not in ("min", "max"):
        return None
    valid = sorted(
        (imp, kwh_per_u)
        for imp, kwh_per_u in zip(epi["improvement"], epi["gpu_kwh_per_unit"], strict=True)
        if kwh_per_u is not None and imp is not None and imp > 0.0
    )
    if not valid:
        return None
    wh_values = sorted(kwh_per_u * 1000.0 for _, kwh_per_u in valid)
    imps = sorted(imp for imp, _ in valid)
    median_wh = wh_values[len(wh_values) // 2]
    median_imp = imps[len(imps) // 2]
    if median_wh <= 0.0:
        unit, energy_scale, delta = "Wh", 1000.0, 1.0
    else:
        unit = "kWh" if median_wh >= 1000.0 else "Wh"
        energy_scale = 1.0 if unit == "kWh" else 1000.0
        base = median_wh / 1000.0 if unit == "kWh" else median_wh
        delta = 10.0 ** (-math.floor(math.log10(base)))
        max_delta = max(1.0, 10.0 ** math.floor(math.log10(median_imp)))
        if delta > max_delta:
            delta = max_delta
    if delta == 1.0:
        step_text = ""
    elif delta < 1.0:
        decimals = max(1, round(-math.log10(delta)))
        step_text = f"{delta:.{decimals}f} "
    else:
        step_text = f"{int(round(delta))} "
    return f"{unit} per {step_text}{metric}", energy_scale * delta


def cmd_compare(args: argparse.Namespace) -> int:
    matched = None
    # Callers that build the arguments themselves need not know of `--same`.
    if getattr(args, "same", None):
        readers, matched = _runs_sharing(args)
    else:
        readers = [_resolve_copy(ref) for ref in args.runs]
        if len(readers) < 2:
            raise ReadError("tt compare: give at least two runs, or one run and --same")
    result = compare(readers)
    if matched:
        result["matched"] = matched
    if args.json:
        print(json_document(result))
        return 0
    lead = _primary_comparison_line(result)
    if lead:
        print(lead)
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
        rows += [["last step", *[_fmt_number(r["last_step"]) for r in result["runs"]]]]
    rows += [["backend", *[backend_label(r, short=True) for r in result["runs"]]]]
    # Two durations, each under its name: from launch to end with every wait between
    # sessions, and the script's own training stretches. Unlabelled, one run's 8 s in
    # `tt ls` stood beside its 24 s here (2026-12-21).
    rows += [["wall time", *[_fmt_duration(r["duration_s"]) for r in result["runs"]]]]
    rows += [["trained", *[_fmt_duration(training_duration(reader, None)) for reader in readers]]]

    energies = result["energy"]
    any_measured = any(e["measured"] for e in energies)
    any_unclaimed = any(e["measured"] and e["used_gpu"] is not True for e in energies)
    all_unclaimed = any_measured and all(
        e["used_gpu"] is not True for e in energies if e["measured"]
    )
    gpu_row_label = "gpu draw (alive)" if all_unclaimed else "gpu energy"

    def _gpu_cell(e: dict[str, Any]) -> str:
        if not e["measured"]:
            return "not measured"
        text = fmt_energy(e["gpu_energy_kwh"])
        if any_unclaimed and not all_unclaimed:
            if e["used_gpu"] is False:
                return f"{text} (GPU unused)"
            if e["used_gpu"] is None:
                return f"{text} (GPU unknown)"
        return text

    rows += [["sensor (GPU only, not wall power)", *[e["sensor"] for e in energies]]]
    rows += [[gpu_row_label, *[_gpu_cell(e) for e in energies]]]
    if any(e["total_energy_kwh"] is not None for e in energies):
        rows += [["total energy", *[fmt_energy(e["total_energy_kwh"]) for e in energies]]]
    if any(e["cost"] is not None for e in energies):
        rows += [["cost", *[fmt_cost(e["cost"], e["currency"]) for e in energies]]]

    region_codes = {(e.get("grid") or {}).get("region", {}).get("code") for e in energies}
    if len(region_codes) > 1:
        print("Caution: the compared runs have different regions (or an unknown region).")
    epi = result["energy_per_improvement"]
    epi_unit = _energy_per_improvement_unit(epi)
    if epi_unit is not None:
        label, scale = epi_unit
        epi_cells = [
            _fmt_number(v * scale) if v is not None else "-" for v in epi["gpu_kwh_per_unit"]
        ]
        rows += [[label, *epi_cells]]

    print(_table(["", *ids], rows))
    from ..store.prices import describe_runs

    for line in describe_runs(
        [
            (run["id"], energy.get("live_price"))
            for run, energy in zip(result["runs"], energies, strict=True)
        ]
    ):
        print(line)
    if epi["reason"]:
        print(f"energy per unit of improvement: {epi['reason']}")
    if any_unclaimed:
        for run, e in zip(result["runs"], energies, strict=True):
            if not e["measured"]:
                continue
            if e["used_gpu"] is False:
                print(
                    f"{run['id']}: GPU draw while the run was alive; "
                    "the run itself did not use the GPU."
                )
            elif e["used_gpu"] is None:
                print(
                    f"{run['id']}: GPU draw while the run was alive; "
                    "the tool cannot tell whether the run used the GPU."
                )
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
    _print_declared(result, ids)
    _print_timings(readers, result)
    if matched:
        # The Compare page draws the same set, one line for each run on every metric.
        runs = ",".join(r["id"] for r in result["runs"])
        print(f"\nplots of these runs: `tt serve`, then {_DASHBOARD}/#/compare?runs={runs}")
    return 0


def _print_declared(result: dict, ids: list[str]) -> None:
    """The declared block of a comparison; its cautions are already printed with the others."""
    declared = result["declared"]
    if not declared["metrics"] and not any(declared["task"]) and not any(declared["primary"]):
        return
    print("\ndeclared metrics (best value and step)")
    rows = []
    for label in ("task", "primary"):
        if any(declared[label]):
            rows.append([label, *[value or "-" for value in declared[label]], ""])
    by_id = {run["id"]: _column(run["id"]) for run in result["runs"]}
    notes: list[str] = []
    for key, entry in declared["metrics"].items():
        cells = [
            f"{_fmt_number(found['value'])} @{found['step']}" if found else "-"
            for found in entry["best"]
        ]
        shown = [
            f"{cell} ({direction})" if direction else "undeclared"
            for cell, direction in zip(cells, entry["directions"], strict=True)
        ]
        excluded = entry.get("excluded") or []
        if entry["best_run"]:
            best_cell = by_id.get(entry["best_run"], "")
        elif excluded:
            best_cell = "none"
        else:
            best_cell = ""
        rows.append([key, *shown, best_cell])
        if excluded:
            parts = ", ".join(f"{item['run']} ({item['reason']})" for item in excluded)
            if entry["best_run"] is None:
                notes.append(f"  {key}: no best run; left out: {parts}")
            else:
                notes.append(f"  {key}: left out of best run: {parts}")
    print(_table(["", *ids, "best run"], rows))
    for note in notes:
        print(note)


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


def _print_timings(readers: list[RunReader], comparison: dict[str, Any] | None = None) -> None:
    # Here, not at the top: the report package is not needed to start tt.
    from ..report.common import timing_ms, timing_rows

    timings = timing_rows(readers, comparison)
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
    from ..paths import trash_dir
    from ..store import trash

    readers = [_resolve(ref) for ref in args.runs]
    for reader in readers:
        # The same question an import and a restore ask: a supervisor whose process is
        # alive may still be writing the run's last files, whatever the state says, while
        # a notebook that finished its run stays alive and its run must still be removable.
        if reader.state() == "running" or run_being_written(reader.status()):
            print(
                f"tt rm: {reader.id} is still running; stop it first with `tt stop {reader.id}`",
                file=sys.stderr,
            )
            return 1
    if args.dry_run:
        target = trash_dir()
        for reader in readers:
            print(f"would move {reader.id} to {target}")
        return 0
    if not require_yes(
        args,
        "tt rm",
        f"move {len(readers)} run(s) to {trash_dir()} ({', '.join(r.id for r in readers)})",
    ):
        return AGENT_REFUSAL_CODE
    for reader in readers:
        try:
            slot = trash.move_to_trash(reader.paths.root, "rm")
        except trash.RunInUse as exc:
            print(f"tt rm: {exc}", file=sys.stderr)
            return 1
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
    if args.force and not require_yes(
        args,
        "tt restore --force",
        f"restore {len(args.runs)} run(s) from trash, replacing any existing copy in the store",
    ):
        return AGENT_REFUSAL_CODE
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
        except LookupError as exc:
            typed = lookup_error(exc)
            code = typed.code if typed else 1
            print(f"tt restore: {exc}", file=sys.stderr)
            break
        except (ValueError, RuntimeError, OSError) as exc:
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
    if args.json and (code == 0 or done):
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
    print(safe_json(json.dumps(reader.annotations())))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from ..store.bundle import export_run

    reader = _resolve(args.run)
    destination = Path(args.output) if args.output else Path.cwd() / f"{reader.id}.ttrun.zip"
    if destination.is_dir():
        destination = destination / f"{reader.id}.ttrun.zip"
    if destination.exists() and not require_yes(
        args, "tt export", f"overwrite existing bundle {destination}"
    ):
        return AGENT_REFUSAL_CODE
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

    if args.force and not require_yes(
        args,
        "tt import --force",
        f"import {args.bundle}, moving any existing run with the same id to the trash",
    ):
        return AGENT_REFUSAL_CODE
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
    if agent_mode():
        env["TT_STRICT_DEVICE"] = "1"
    try:
        argv, env = envspec.build(spec, command, env)
    except (FileNotFoundError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}
    env["PYTHONPATH"] = os.pathsep.join(p for p in (_sdk_path(), env.get("PYTHONPATH", "")) if p)
    # Imported here: `envs` reads the launcher. Only `PATH` is searched, never the
    # working directory, which may be a project that arrived from elsewhere.
    from ..envs.tools import child_path, resolve_command

    started = time.perf_counter()
    try:
        argv[0] = resolve_command(argv[0], child_path(env))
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


_DOCTOR_PACKAGES = ("torch", "transformers", "lightning", "sentence-transformers", "numpy")


def _doctor_packages() -> list[tuple[str, str]]:
    """Installed versions of common training packages, read without importing them."""
    import importlib.metadata

    versions: list[tuple[str, str]] = []
    for name in _DOCTOR_PACKAGES:
        try:
            ver = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            ver = "not installed"
        versions.append((name, ver))
    return versions


def cmd_doctor(args: argparse.Namespace) -> int:
    import platform

    from ..probes import probe_candidates, sample_once
    from ..probes.hardware import system_info
    from ..probes.metrics import metric_unit

    if args.backend:
        _validate_backend_names([b.strip() for b in args.backend.split(",")], "tt doctor")

    if args.smoke and not require_yes(
        args,
        "tt doctor --smoke",
        "run smoke-test training code on the configured devices and write cache files",
    ):
        return AGENT_REFUSAL_CODE
    print(f"reapoch {__version__}")
    print(f"  {'python':<22} {platform.python_version()} ({platform.python_implementation()})")
    print(f"  {'platform':<22} {platform.system()} {platform.release()} ({platform.machine()})")
    for pkg, ver in _doctor_packages():
        print(f"  {pkg:<22} {ver}")
    # These three lines keep their old spacing: scripts and tests read them.
    print(f"  store        {_tilde(tt_home())}")
    print(f"  store source {settings.load().store_source()}")
    print("  config       tt config path")
    print(f"  agent mode   {'on' if agent_mode() else 'off'}")
    hardware = system_info(refresh=True)
    print("\nhardware")
    for key in ("gpu", "gpu_driver", "gpu_vram_mb", "cpu", "cpu_threads", "ram_gb", "os",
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
        shown = [
            f"{k}{' (emulated)' if k == 'bf16' and v and caps.get('bf16_native') is False else ''}="
            f"{'yes' if v else 'no'}"
            for k, v in caps.items()
            if isinstance(v, bool) and k != "bf16_native"
        ]
        if shown:
            print(f"             capabilities: {' '.join(shown)}")
        amp = result.get("amp") or {}
        if amp.get("supported") and amp.get("grad_scaler") is False:
            # Timed without a scaler, which the Trainer never does: it would train in
            # full precision here, so a speed is not offered as a reason to turn it on.
            print(
                "             mixed precision: not used here, float16 needs a gradient scaler "
                f"and none works ({amp.get('grad_scaler_reason')}); the Trainer trains in "
                "full precision"
            )
        elif amp.get("supported") and caps.get("amp") is False:
            # The same check the Trainer goes by: a speed measured where float16 did not
            # give the right numbers is no reason to turn it on.
            print(
                "             mixed precision: not used here, its check did not pass on this "
                "backend (amp=no); the Trainer trains in full precision"
            )
        elif amp.get("supported") and amp.get("speedup"):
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


def _home_source_text(loaded: settings.Settings) -> str:
    """Plain-English origin of the active store directory."""
    source = loaded.store_source()
    if source == "environment":
        return "set by the TT_HOME environment variable"
    if source == "default":
        return "the default"
    for layer in loaded.layers:
        if layer.name == source:
            return f"set in {_tilde(layer.path)}"
    return f"set in {source}"


def cmd_home(args: argparse.Namespace) -> int:
    loaded = settings.load()
    if getattr(args, "json", False):
        print(json_document({"path": str(tt_home().resolve()), "source": loaded.store_source()}))
    elif args.path:
        print(tt_home().resolve())
    else:
        print(f"{_tilde(tt_home())} ({_home_source_text(loaded)})")
    return 0


# --- server and reports (optional pieces, imported on use) -------------------


def cmd_serve(args: argparse.Namespace) -> int:
    if args.allow_actions and not require_yes(
        args,
        "tt serve --allow-actions",
        f"start the dashboard server at {args.host}:{args.port} with action execution enabled",
    ):
        return AGENT_REFUSAL_CODE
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


class _RootParser(Parser):
    """Top-level parser whose `-h` / `--help` begins with the `tt` overview."""

    def format_help(self) -> str:
        return OVERVIEW + "\n" + super().format_help()


def build_parser() -> argparse.ArgumentParser:
    parser = _RootParser(prog="tt", description="Local-first training tracker")
    parser.add_argument("--version", action="version", version=f"tt {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True, parser_class=Parser)

    p = sub.add_parser(
        "run",
        help="run a training command under supervision",
        epilog=(
            "examples:\n"
            "  tt run --backend rocm -- python train.py lr=3e-4\n"
            "  tt run --detach -- python train.py"
        ),
    )
    add_run_arguments(p)
    p.add_argument(
        "--detach",
        action="store_true",
        help="start the run in the background and return at once; it keeps going when the "
        "terminal or SSH connection closes",
    )
    p.add_argument("--json", action="store_true", help="with --detach, print the new run as JSON")
    # Used by the background copy that --detach starts; not for typing.
    p.add_argument("--detached", help=argparse.SUPPRESS)
    p.add_argument("--run-id", help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser(
        "resume",
        help="relaunch a run from its latest checkpoint",
        epilog="example:\n  tt resume latest --backend cpu",
    )
    p.add_argument("run", help="run id, unique part of one, or name")
    p.add_argument("--backend", help="resume on a different backend")
    p.add_argument("--quiet", action="store_true", help="do not echo the command's output")
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser(
        "stop",
        help="ask a run to stop gracefully",
        epilog="examples:\n  tt stop latest\n  tt stop latest --at epoch",
    )
    p.add_argument("run", help="run id, unique part of one, or name")
    stop_mode = p.add_mutually_exclusive_group()
    stop_mode.add_argument(
        "--at",
        choices=("step", "epoch"),
        default="step",
        help="stop after the current step (default) or epoch",
    )
    stop_mode.add_argument("--cancel", action="store_true", help="withdraw a pending request")
    stop_mode.add_argument(
        "--kill", action="store_true", help="end the process tree as a last resort"
    )
    p.add_argument("--yes", action="store_true", help="confirm --kill in agent mode")
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser(
        "ls",
        help="list runs, newest first",
        epilog="examples:\n  tt ls\n  tt ls --project demo -n 50",
    )
    p.add_argument("-p", "--project", help="only runs in this project")
    p.add_argument(
        "-n",
        "--limit",
        type=int,
        default=20,
        help="maximum number of runs to show (default 20)",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="include archived runs (it does not lift the limit: see -n)",
    )
    p.add_argument("--json", action="store_true", help="print strict JSON")
    p.set_defaults(func=cmd_ls)

    p = sub.add_parser(
        "show",
        help="everything recorded about one run",
        epilog="example:\n  tt show latest",
    )
    p.add_argument("run", nargs="?", default="latest", help="run id, unique part of one, or name")
    p.add_argument("--json", action="store_true", help="print strict JSON")
    p.add_argument(
        "--local",
        action="store_true",
        help="with --json, print the record as stored: with the `local` block of the "
        "provenance (host, user, working directory, interpreter and other local paths) and "
        "with the home directory spelled out. Without it the block is left out and the home "
        "directory is written as ~",
    )
    p.set_defaults(func=cmd_show)

    p = sub.add_parser(
        "compare",
        help="compare two or more runs",
        epilog=("examples:\n  tt compare RUN1 RUN2\n  tt compare latest --same data,code"),
    )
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
    p.add_argument("--json", action="store_true", help="print strict JSON")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser(
        "validate",
        help="check a run directory against the format",
        epilog="example:\n  tt validate latest",
    )
    p.add_argument("run", nargs="?", default="latest", help="run id, unique part of one, or name")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser(
        "rm",
        help="move runs to the trash folder",
        epilog="examples:\n  tt rm RUN\n  tt rm RUN --dry-run",
    )
    p.add_argument("runs", nargs="+", help="run id(s), unique part(s), or name(s)")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print what would be moved without moving anything",
    )
    p.add_argument(
        "--yes", action="store_true", help="confirm moving runs to the trash in agent mode"
    )
    p.set_defaults(func=cmd_rm)

    p = sub.add_parser(
        "restore",
        help="bring runs back from the trash; with no run, list what is in it",
        epilog="examples:\n  tt restore\n  tt restore NAME",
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
    p.add_argument("--json", action="store_true", help="print JSON")
    p.add_argument(
        "--yes", action="store_true", help="confirm overwriting with --force in agent mode"
    )
    p.set_defaults(func=cmd_restore)

    p = sub.add_parser(
        "tag",
        help="edit tags, note and archive flag",
        epilog=(
            "examples:\n"
            '  tt tag latest --add baseline --note "first run"\n'
            "  tt tag latest --archive"
        ),
    )
    p.add_argument("run", help="run id, unique part of one, or name")
    p.add_argument("--add", action="append", help="tag to add (repeatable)")
    p.add_argument("--remove", action="append", help="tag to remove (repeatable)")
    p.add_argument("--note", help="free-text note")
    p.add_argument("--archive", action="store_true", help="hide the run from default `tt ls`")
    p.add_argument("--unarchive", action="store_true", help="show the run in default `tt ls` again")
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
        epilog=("examples:\n  tt export latest\n  tt export latest -o run.ttrun.zip --checkpoints"),
    )
    p.add_argument("run", help="run id, unique part of one, or name")
    p.add_argument("-o", "--output", help="output zip path")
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
    p.add_argument(
        "--yes",
        action="store_true",
        help="confirm overwriting an existing bundle in agent mode",
    )
    p.set_defaults(func=cmd_export)

    p = sub.add_parser(
        "import",
        help="add a bundle to the local store",
        epilog="examples:\n  tt import run.ttrun.zip\n  tt import run.ttrun.zip --force",
    )
    p.add_argument("bundle", help="path to a .ttrun.zip bundle")
    p.add_argument(
        "--force",
        action="store_true",
        help="replace a run of the same id that is in the store already; "
        "the replaced copy goes to the trash",
    )
    p.add_argument(
        "--yes",
        action="store_true",
        help="confirm replacing an existing run in agent mode",
    )
    p.set_defaults(func=cmd_import)

    p = sub.add_parser(
        "doctor",
        help="show hardware, probes and backends; --smoke tests them",
        epilog="examples:\n  tt doctor\n  tt doctor --smoke --backend cpu",
    )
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
    p.add_argument("--yes", action="store_true", help="confirm --smoke in agent mode")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser(
        "home",
        help="print the store location",
        epilog="examples:\n  tt home\n  tt home --path",
    )
    p.add_argument(
        "--path", action="store_true", help="print the full path and nothing else, for scripts"
    )
    p.add_argument("--json", action="store_true", help="print strict JSON")
    p.set_defaults(func=cmd_home)

    p = sub.add_parser(
        "serve",
        help="start the local dashboard",
        epilog="examples:\n  tt serve\n  tt serve --port 8765 --no-browser",
    )
    p.add_argument("--host", default="127.0.0.1", help="address to bind (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765, help="port to listen on (default 8765)")
    p.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    # A flag only, on purpose: no settings file and no environment variable can
    # turn it on, so nothing that arrives with a project can.
    p.add_argument(
        "--allow-actions",
        action="store_true",
        help="let the dashboard create environments and start their interpreters. Off by "
        "default, and refused together with a --host that is not this machine",
    )
    p.add_argument("--yes", action="store_true", help="confirm --allow-actions in agent mode")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser(
        "reindex",
        help="rebuild the index database from run directories",
        epilog="example:\n  tt reindex",
    )
    p.set_defaults(func=cmd_reindex)

    p = sub.add_parser(
        "report",
        help="write a self-contained HTML and Markdown report",
        epilog="examples:\n  tt report latest\n  tt report RUN1 RUN2 -o report/",
    )
    p.add_argument("runs", nargs="+", help="run id(s), unique part(s), or name(s)")
    p.add_argument("-o", "--output", help="output directory")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser(
        "log-entry",
        help="draft an experiment-log entry for a run",
        description="Write a draft of an experiment-log entry for a run as a Markdown file, "
        "and print the file's path. A file that is there already is never replaced.",
        epilog="examples:\n  tt log-entry latest\n  tt log-entry latest --baseline RUN",
    )
    p.add_argument("run", nargs="?", default="latest", help="default: the latest run")
    p.add_argument("--baseline", metavar="RUN", help="a run to set the entry's numbers against")
    p.add_argument(
        "-o",
        "--output",
        help="a file ending in .md, or a directory; default: docs/log/ in the working directory",
    )
    p.set_defaults(func=cmd_log_entry)

    # The other commands live in their own modules.
    from . import (
        agent_cli,
        config_cli,
        demo_cli,
        diagnose_cli,
        energy_cli,
        env_cli,
        gc_cli,
        grid_cli,
        preflight_cli,
        price_cli,
        project_cli,
        queue_cli,
        read_cli,
        region_cli,
        registry_cli,
        remote_cli,
        storage_cli,
        sweep_cli,
        trace_cli,
    )

    agent_cli.register(sub)
    config_cli.register(sub)
    demo_cli.register(sub)
    energy_cli.register(sub)
    price_cli.register(sub)
    grid_cli.register(sub)
    region_cli.register(sub)
    env_cli.register(sub)
    gc_cli.register(sub)
    storage_cli.register(sub)
    read_cli.register(sub)
    diagnose_cli.register(sub)
    project_cli.register(sub)
    queue_cli.register(sub)
    sweep_cli.register(sub)
    registry_cli.register(sub)
    trace_cli.register(sub)
    preflight_cli.register(sub)
    remote_cli.register(sub)
    return parser


# Every command may print text a run recorded, and a run can come from someone else, so what
# they print has its control characters escaped. Not the dashboard's server: it prints
# nothing of a run's, and its library colours what it logs. A training's own output is
# passed on as bytes and is not touched.
UNESCAPED = frozenset({"serve"})


def _is_detach_json(words: list[str]) -> bool:
    """Whether this is `tt run --detach --json`, looking only at words before `--`.

    After `--` the words are the training command's own, which may say
    `--detach` or `--json` for itself.
    """
    if not words or words[0] != "run":
        return False
    options = words[1 : words.index("--")] if "--" in words else words[1:]
    return "--detach" in options and "--json" in options


def _error_payload(
    kind: str,
    message: str,
    hint: str | None = None,
    candidates: list[str] | None = None,
) -> dict[str, Any]:
    error: dict[str, Any] = {"kind": kind, "message": message}
    if hint:
        error["hint"] = hint
    if candidates:
        error["candidates"] = list(candidates)
    return {"error": error}


_ISSUES_URL = "https://github.com/waramos/reapoch/issues"


def _write_crash_log(words: list[str], exc: BaseException) -> Path:
    """Write crash diagnostics to an owner-only `crashes` directory in the store."""
    import platform
    import traceback

    home = ensure_store(tt_home())
    crashes = home / "crashes"
    private_mkdir(crashes)
    if sys.platform != "win32":
        crashes.chmod(0o700)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    command = " ".join(redact_argv(["tt", *words]))
    trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip()
    body = "\n".join(
        [
            f"reapoch {__version__}",
            f"python {platform.python_version()}",
            f"platform {platform.platform()}",
            f"command {command}",
            "",
            trace,
            "",
        ]
    )
    for attempt in range(100):
        name = f"crash-{stamp}.log" if attempt == 0 else f"crash-{stamp}-{attempt + 1}.log"
        path = crashes / name
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(body)
            return path
        except FileExistsError:
            continue
    raise OSError("could not choose a unique crash log file name")


def _handle_covered_error(exc: BaseException, words: list[str]) -> int:
    message = str(exc)
    if isinstance(exc, Refusal):
        kind, code, hint, candidates = exc.kind, exc.exit_code, exc.hint, exc.candidates
    else:
        typed = (
            exc
            if isinstance(exc, ReadError)
            else (lookup_error(exc) if isinstance(exc, LookupError) else None)
        )
        if typed:
            kind, code = typed.kind, typed.code
            hint, candidates = typed.hint, typed.candidates
        else:
            kind, code, hint, candidates = "error", 1, None, None
    if "--json" in words:
        print(json_document(_error_payload(kind, message, hint, candidates)))
    print(safe_text(message), file=sys.stderr)
    return code


def _handle_unexpected_error(exc: BaseException, words: list[str], covered: bool) -> int:
    detail = " ".join(str(exc).splitlines()).strip()
    summary = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
    if covered and "--json" in words:
        print(json_document(_error_payload("internal", summary)))
    try:
        crash_path = _write_crash_log(words, exc)
        location = f"Crash log written to {crash_path}"
    except OSError as write_exc:
        location = f"Crash log could not be written ({write_exc})"
    cmd = words[0] if words and not words[0].startswith("-") else ""
    prefix = f"tt {cmd}" if cmd else "tt"
    print(f"{prefix}: unexpected error: {safe_text(summary)}", file=sys.stderr)
    print(location, file=sys.stderr)
    print(
        f"Read it for anything private before attaching it to a bug report at {_ISSUES_URL}",
        file=sys.stderr,
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    words = list(sys.argv[1:] if argv is None else argv)
    covered = bool(words) and (
        words[0] in COVERED
        or words[0] in {"price", "region", "grid"}
        or words[0] == "preflight"
        or _is_detach_json(words)
    )
    try:
        if not words:
            print(OVERVIEW, end="")
            return 0
        args = build_parser().parse_args(words)
        if words[0] in UNESCAPED:
            return int(args.func(args) or 0)
        # None of what a run recorded may drive the terminal. A JSON document is left as it is,
        # and is asked for by the parsed flag: a run or a script can be given `--json` as well.
        # `pythonw` has no streams at all, and `print` passes over a stream that is None.
        out, err = sys.stdout, sys.stderr
        if out is not None and not getattr(args, "json", False):
            out = SafeStream(out)
        with (
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(None if err is None else SafeStream(err)),
        ):
            return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return 130
    except UsageError as exc:
        # What argparse itself prints, and its exit code; the document is extra.
        if covered and "--json" in words:
            print(json_document(_error_payload(exc.kind, str(exc), exc.hint, exc.candidates)))
        print(exc.stderr_text(), end="", file=sys.stderr)
        raise SystemExit(2) from None
    except SystemExit as exc:
        if not isinstance(exc.code, str):
            raise
        if not covered:
            text = safe_text(exc.code)  # it can quote what a run recorded, as above
            if isinstance(exc, Refusal) and words[0] in ("stop", "rm", "restore"):
                print(text, file=sys.stderr)
                return exc.exit_code
            if text != exc.code:
                raise SystemExit(text) from None
            raise
        return _handle_covered_error(exc, words)
    except ReadError as exc:
        if not covered:
            raise SystemExit(safe_text(str(exc))) from None
        return _handle_covered_error(exc, words)
    except EnvironmentMissing as exc:
        # Raised before any run is written, from every command that launches: run, resume,
        # the queue and a search. It is the user's mistake to fix, not an unexpected error.
        if covered:
            return _handle_covered_error(exc, words)
        print(f"tt: {exc}; check the path given with -e", file=sys.stderr)
        return 1
    except RunStillRunning as exc:
        if covered:
            return _handle_covered_error(exc, words)
        print(f"tt: {exc}", file=sys.stderr)
        return 1
    except (LookupError, OSError, ValueError) as exc:
        if covered:
            return _handle_covered_error(exc, words)
        if os.environ.get("TT_TRACEBACK") == "1":
            raise
        return _handle_unexpected_error(exc, words, covered)
    except Exception as exc:
        if os.environ.get("TT_TRACEBACK") == "1":
            raise
        return _handle_unexpected_error(exc, words, covered)


if __name__ == "__main__":
    sys.exit(main())
