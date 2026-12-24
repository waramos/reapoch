"""Facts about what happened in one run, each with where it was read from.

This reads a run's files and nothing else: no framework is imported, no
checkpoint is loaded and no device is touched. It reports what the files
establish and gives no verdict. It never guesses what a metric means from its
name; a metric's direction and split are used only when the run declared them.
Where a fact could not be established the report says so and why.

Standard library only. Every fact is computed here so that another interface can
call `diagnose` and print the same facts.
"""

from __future__ import annotations

import math
import re
import socket
from datetime import UTC, datetime
from typing import Any

from .._util import read_jsonl, unreadable_jsonl_tail
from .compare import _object, timing_breakdown
from .declarations import best as best_declared
from .declarations import load as load_declarations
from .read_output import frame_info, read_logs, recorded_traceback, traceback_info
from .reader import RunReader, _number, run_process_alive
from .retention import saves
from .summary import stale_duration_text, summarize, training_duration

SCHEMA = 1
MESSAGE_LIMIT = 300
SCALARS = "metrics/scalars.jsonl"

# Every check the report can make, in the order of its sections. `N of M checks
# could run` counts these.
CHECKS = (
    "completion.state",
    "completion.stop",
    "completion.failure",
    "completion.failure_location",
    "numbers.nonfinite",
    "backend.reported",
    "backend.operator_fallbacks",
    "declared.best_values",
    "declared.checkpoint",
    "validation.logged",
    "curves.last_quarter",
    "curves.split_gap",
    "step_time.breakdown",
)


_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}


def data(value: Any, limit: int = MESSAGE_LIMIT) -> str:
    """Text that came from training, safe to print: control characters are escaped.

    A message or a metric name is data, so it must not be able to start a line
    of its own, move the cursor or look like a heading.
    """
    text = str(value)
    cut = len(text) > limit
    text = text[:limit]
    out = []
    for char in text:
        if char.isprintable():
            out.append(char)
        elif char in _ESCAPES:
            out.append(_ESCAPES[char])
        elif ord(char) < 256:
            out.append(f"\\x{ord(char):02x}")
        else:
            out.append(f"\\u{ord(char):04x}")
    return "".join(out) + ("..." if cut else "")


def num(value: Any) -> str:
    """A number for a sentence: six significant digits; JSON keeps the full value."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def seconds(value: float) -> str:
    if value < 60:
        return f"{value:.1f} s"
    if value < 3600:
        return f"{int(value // 60)} min {int(value % 60):02d} s"
    return f"{int(value // 3600)} h {int(value % 3600 // 60):02d} min"


def _fact(id_: str, text: str, source: str, **numbers: Any) -> dict[str, Any]:
    return {"id": id_, "text": text, "source": source, **numbers}


def _skip(check: str, reason: str, **extra: Any) -> dict[str, Any]:
    return {"check": check, "reason": reason, **extra}


def _section(
    facts: list[dict[str, Any]], skipped: list[dict[str, Any]], **extra: Any
) -> dict[str, Any]:
    return {"facts": facts, "not_assessed": skipped, **extra}


# --- completion -------------------------------------------------------------


def _process_alive(status: dict[str, Any]) -> bool | None:
    """Whether the run's own process is alive on this machine, or None when unknown."""
    if status.get("host") and status["host"] != socket.gethostname():
        return None
    pids = [status.get(k) for k in ("pid", "supervisor_pid") if status.get(k)]
    # Against the session's start too: after a restart the id may be another program's.
    return any(run_process_alive(pid, status) for pid in pids) if pids else None


def _stop_request(reader: RunReader, info: dict[str, Any]) -> dict[str, Any] | None:
    """The last stop request the run recorded, unless a later event cancelled it."""
    request = None
    for event in reader.events():
        if event.get("type") == "stop_requested":
            request = {"kind": event.get("kind"), "source": "events.jsonl"}
        elif event.get("type") == "stop_cancelled":
            request = None
    if request is None and info.get("stop_requested"):
        request = {"kind": info["stop_requested"], "source": "control/stop"}
    return request


def _failure_location(reader: RunReader) -> tuple[str, str, dict] | None:
    """The traceback of a failure, where it was found, and the frame to show (see `frame_info`)."""
    command = reader.launch().get("command")
    result = read_logs(reader, ("stdout", "stderr"), 40, False, 65536, True)
    modified = result.pop("modified")
    result.pop("offsets")
    found = traceback_info({**result, "modified": modified}, command)
    if found["traceback"]:
        return found["traceback"], f"{found['stream']}.log", found
    recorded = recorded_traceback(reader)
    if recorded:
        return recorded[0], recorded[1], frame_info(recorded[0], command)
    return None


def _nul_log_tail(path) -> int:
    """Count trailing unwritten NUL bytes in a captured text log."""
    count = 0
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            position = handle.tell()
            while position:
                size = min(position, 8192)
                position -= size
                handle.seek(position)
                block = handle.read(size)
                trailing = len(block) - len(block.rstrip(b"\x00"))
                count += trailing
                if trailing != size:
                    break
    except OSError:
        pass
    return count


def _memory_size(value):
    # Someone else's bundle can hold text, or a number too large for a float, here.
    value = _number(value)
    if value is None:
        return "unknown"
    for unit, scale in (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)):
        if value >= scale:
            return f"{value / scale:.1f} {unit}"
    return f"{value:g} bytes"


def _preflight_facts(reader, failure):
    events = reader.events()
    checks = [event for event in events if event.get("type") == "preflight"]
    if not checks:
        return []
    # An event from someone else's bundle can hold anything where an object or a list belongs.
    report = _object(checks[-1].get("report"))
    resources = _object(report.get("resources"))
    facts = []
    for key, resource in resources.items():
        resource = _object(resource)
        verdict = resource.get("status")
        # A tuple, not a set: a crafted status can be a list, which a set cannot be searched for.
        if verdict not in ("fits", "tight", "does not fit"):
            continue
        text = (
            f"Pre-flight {key}: {verdict}; needed "
            f"{_memory_size(resource.get('needed_low_bytes'))} to "
            f"{_memory_size(resource.get('needed_high_bytes'))}, "
            f"{_memory_size(resource.get('free_bytes'))} free."
        )
        # A key such as `text` or `source` in the resource must not replace the fact's own.
        fact = _fact("preflight", text, "events.jsonl", resource=key)
        facts.append({**fact, **{k: v for k, v in resource.items() if k not in fact}})
    refused = [event for event in events if event.get("type") == "preflight_refused"]
    legacy_refusal = isinstance(failure, dict) and failure.get("type") == "PreflightError"
    if refused or legacy_refusal:
        suggestions = (refused[-1] if refused else report).get("suggestions")
        suggestions = suggestions if isinstance(suggestions, list) else []
        facts.append(
            _fact(
                "preflight_refused",
                "The run was stopped by the pre-flight check before the model "
                "was moved to the GPU. " + " ".join(data(item, 2000) for item in suggestions),
                "events.jsonl" if refused else "events.jsonl; status.json",
                suggestions=suggestions,
            )
        )
    elif isinstance(failure, dict):
        message = (str(failure.get("type", "")) + " " + str(failure.get("message", ""))).lower()
        # The word, not the letters: `bedroom/001.png not found` is not out of memory.
        oom = bool(re.search(r"outofmemory|out of memory|\boom\b", message))
        tight = any(_object(resource).get("status") == "tight" for resource in resources.values())
        if oom and (tight or report.get("mode") == "warn"):
            suggestions = report.get("suggestions")
            suggestions = suggestions if isinstance(suggestions, list) else []
            facts.append(
                _fact(
                    "preflight_oom",
                    "The run failed with an out-of-memory error after the pre-flight check "
                    + (
                        "was allowed through under TT_PREFLIGHT=warn. "
                        if report.get("mode") == "warn"
                        else "called memory tight. "
                    )
                    + " ".join(data(item, 2000) for item in suggestions),
                    "events.jsonl; status.json",
                    suggestions=suggestions,
                )
            )
    return facts


def _completion(reader: RunReader, info: dict[str, Any]) -> dict[str, Any]:
    facts: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    status = reader.status()
    state = info["state"]
    exit_code = status.get("exit_code")
    duration = info["duration_s"]

    parts = [f"recorded as {data(state)}"]
    if exit_code is not None:
        parts.append(f"exit code {data(exit_code)}")
    elif state in ("failed", "finished", "stopped"):
        parts.append("no exit code recorded")
    # Two durations: from the launch to the end, with the environment's start, the imports
    # and any wait between sessions, and the script's own stretches from `tt.init` to its
    # end, which is what `tt ls` lists. One of them alone read as a disagreement with the
    # other command (2026-12-21).
    trained = training_duration(reader, None) if state != "stale" else None
    both = duration is not None and trained is not None and abs(duration - trained) >= 1.0
    if duration is not None:
        text = f"ran {stale_duration_text(info, seconds) or seconds(duration)}"
        if both:
            text += f" from launch to end ({seconds(trained)} of it in the script's own sessions)"
        parts.append(text)
    facts.append(
        _fact(
            "state",
            "The run is " + ", ".join(parts) + ".",
            "status.json; events.jsonl" if both else "status.json",
            state=state,
            exit_code=exit_code,
            duration_s=duration,
            training_s=trained,
            started_at=info["started_at"],
            ended_at=info["ended_at"],
        )
    )
    if state == "stale":
        pulled = reader.launch().get("pulled_from") if reader.is_imported() else None
        alive = None if pulled else _process_alive(status)
        if alive is False:
            text = "It is recorded as running, but its process is gone and it has stopped writing."
        else:
            text = (
                "It is recorded as running and has stopped writing; its process "
                "cannot be checked from this machine."
            )
        facts.append(
            _fact(
                "process_gone",
                text,
                "status.json",
                recorded_state=status.get("state"),
                process_alive=alive,
                last_activity=reader.last_activity() or None,
            )
        )

        if pulled:
            last_write = reader.last_activity() or None
            changed = (
                datetime.fromtimestamp(last_write, UTC).strftime("%Y-%m-%d %H:%M UTC")
                if last_write is not None
                else "an unknown time"
            )
            facts.append(
                _fact(
                    "pulled_copy",
                    f"This copy was pulled from {data(pulled)} and last changed at {changed}; "
                    "pull again with `tt pull` to see whether the run has moved on.",
                    "launch.json; status.json; file modification times",
                    pulled_from=pulled,
                    last_write_at=last_write,
                )
            )

    if state == "stale" or (state == "failed" and exit_code is None):
        paths = [
            reader.paths.checkpoint_manifest,
            reader.paths.events,
            *sorted((reader.paths.root / "metrics").glob("*.jsonl")),
            reader.paths.root / "stdout.log",
            reader.paths.root / "stderr.log",
        ]
        for path in paths:
            count = _nul_log_tail(path) if path.suffix == ".log" else unreadable_jsonl_tail(path)
            if not count:
                continue
            with open(path, "rb") as handle:
                handle.seek(-count, 2)
                has_nul = False
                while block := handle.read(8192):
                    if b"\x00" in block:
                        has_nul = True
                        break
            if has_nul:
                source = path.relative_to(reader.paths.root).as_posix()
                facts.append(
                    _fact(
                        "machine_stop",
                        f"The last {count} bytes of {data(source)} were never written: the machine "
                        "itself stopped (power loss, freeze or reset), "
                        "not only the training process.",
                        source,
                    )
                )

    request = _stop_request(reader, info)
    if request is not None:
        kind = request["kind"] if request["kind"] in ("step", "epoch") else "unspecified"
        if state == "stopped":
            text = f"The run was stopped on request (kind: {kind})."
        elif state in ("finished", "failed"):
            text = f"A stop was requested (kind: {kind}), and the run is recorded as {state}."
        else:
            text = f"A stop request is pending (kind: {kind})."
        facts.append(_fact("stop", text, request["source"], requested=True, kind=request["kind"]))
    elif state == "stopped":
        facts.append(
            _fact(
                "stop",
                "The run is recorded as stopped, and no stop request is recorded for it.",
                "status.json",
                requested=False,
                kind=None,
            )
        )
    else:
        facts.append(
            _fact(
                "stop", "No stop request is recorded.", "events.jsonl", requested=False, kind=None
            )
        )

    failure = status.get("failure")
    failed = state == "failed" or isinstance(failure, dict)
    failure_info = None
    if failed:
        if isinstance(failure, dict):
            kind, message = failure.get("type"), failure.get("message")
            failure_info = {"type": kind, "message": message}
            facts.append(
                _fact(
                    "failure",
                    f'The failure recorded is {data(kind)}: "{data(message)}".',
                    "status.json",
                    **failure_info,
                )
            )
        else:
            skipped.append(
                _skip(
                    "completion.failure",
                    "the run is failed but status.json holds no failure record",
                )
            )
        located = _failure_location(reader)
        if located is None:
            captured = reader.paths.stdout.exists() or reader.paths.stderr.exists()
            reason = (
                "no Python traceback is in stdout.log, stderr.log, status.json or events.jsonl"
                if captured
                else "the output was not captured (the script was probably not started with "
                "`tt run`) and the run recorded no traceback"
            )
            if not captured and reader.is_imported():
                reason = (
                    "the run was imported from a bundle that does not hold its output; "
                    "`tt export --include-logs` on the machine it ran on includes it; "
                    "the run recorded no traceback"
                )
            skipped.append(_skip("completion.failure_location", reason))
        else:
            traceback, source, shown = located
            last_line = traceback.rstrip("\n").split("\n")[-1]
            exception = re.fullmatch(r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)(?:: ?(.*))?", last_line)
            if exception:
                kind, message = exception.group(1), exception.group(2) or ""
                facts.append(
                    _fact(
                        "captured_exception",
                        f'The traceback ends with {data(kind)}: "{data(message)}".',
                        source,
                        type=kind,
                        message=message,
                    )
                )
            frame, basis = shown["frame"], shown["frame_basis"]
            where = ""
            if frame:
                where = f"{data(frame['file'])}, line {frame['line']}, in {data(frame['function'])}"
            if basis == "path":
                text = f"The innermost frame in the user's own code is {where}."
            elif basis == "script":
                text = (
                    "The file paths were shortened, so the frame is chosen by the script's name: "
                    f"the innermost frame in the run's own script is {where}."
                )
            elif basis == "outermost":
                text = (
                    "The run was recorded with file paths shortened, so which frame is the "
                    f"user's cannot be told. The outermost frame is {where}."
                )
            else:
                text = (
                    "The traceback has no frame in the user's own code: every frame is in "
                    "the standard library, an installed package or a string."
                )
            facts.append(_fact("failure_location", text, source, frame=frame, frame_basis=basis))
    if any(event.get("type") == "oom" for event in reader.events()):
        facts.append(_fact("oom", "The run recorded an out-of-memory event.", "events.jsonl"))
    facts.extend(_preflight_facts(reader, failure))
    facts.append(
        _fact(
            "note",
            "Completion says nothing about whether the model learned.",
            "status.json",
        )
    )
    return _section(
        facts,
        skipped,
        state=state,
        exit_code=exit_code,
        duration_s=duration,
        failure=failure_info,
        **({"last_write_at": info["last_write_at"]} if "last_write_at" in info else {}),
        failed=failed,
    )


# --- numbers ----------------------------------------------------------------


def _numbers(series: dict[str, list[tuple[int, float, float]]]) -> dict[str, Any]:
    facts: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    if not series:
        skipped.append(_skip("numbers.nonfinite", "the run logged no metrics"))
        return _section(facts, skipped, metrics_checked=0, nonfinite=[])
    found = []
    for name, points in series.items():
        bad = [p for p in points if not math.isfinite(p[2])]
        if bad:
            found.append(
                {"metric": name, "count": len(bad), "of": len(points), "first_step": bad[0][0]}
            )
    for item in found:
        facts.append(
            _fact(
                "nonfinite",
                f"{data(item['metric'])} has {item['count']} non-finite value(s) in "
                f"{item['of']} points; the first is at step {item['first_step']}.",
                SCALARS,
                **item,
            )
        )
    if not found:
        facts.append(
            _fact(
                "nonfinite",
                f"No non-finite values in {len(series)} metric{'' if len(series) == 1 else 's'}.",
                SCALARS,
                metrics_checked=len(series),
            )
        )
    return _section(facts, skipped, metrics_checked=len(series), nonfinite=found)


# --- backend ----------------------------------------------------------------


def _backend(reader: RunReader, info: dict[str, Any]) -> dict[str, Any]:
    facts: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    status = info["backend_status"]
    name, requested = info["backend"], info["backend_requested"]
    device = info["device_name"]
    where = f" on {data(device)}" if device else ""
    if not name:
        text = (
            "The script never reported which device it used "
            f"(requested: {data(requested or 'not recorded')}), so the backend is not verified."
        )
    elif status == "confirmed":
        text = (
            f"The run reports backend {data(name)}{where}, and a device check that ran on it "
            "matched the CPU: verified."
        )
    elif status == "fallback":
        text = (
            f"The run requested {data(info['fallback_from'] or requested)} and used "
            f"{data(name)}{where}: a fallback. It is not verified as the one requested."
        )
    elif status == "failed":
        text = f"The run reports backend {data(name)}{where}; its device check failed."
    elif status == "mixed":
        text = (
            f"The run reports backend {data(name)}{where} at its end, and the backend changed "
            "during the run: it is not verified as one backend."
        )
    else:
        text = (
            f"The run reports backend {data(name)}{where}; no device check ran on it, so it "
            "is reported and not verified."
        )
    facts.append(
        _fact(
            "backend",
            text,
            "provenance.json",
            backend=name,
            requested=requested,
            status=status,
            verified=status == "confirmed",
            fallback_from=info["fallback_from"],
            device_name=device,
            framework=info["framework"],
        )
    )
    events = reader.events()
    changes = [e for e in events if e.get("type") == "backend_fallback"]
    if changes:
        first = changes[0]
        facts.append(
            _fact(
                "backend_fallback_events",
                f"{len(changes)} backend fallback event(s) were recorded; the first requested "
                f"{data(first.get('requested'))} and used {data(first.get('used'))}.",
                "events.jsonl",
                count=len(changes),
                first_requested=first.get("requested"),
                first_used=first.get("used"),
            )
        )
    ops = [e for e in events if e.get("type") == "op_cpu_fallback"]
    names: list[str] = []
    for event in ops:
        op = event.get("op")
        if isinstance(op, str) and op not in names:
            names.append(op)
    if ops:
        shown = ", ".join(data(n, 80) for n in names[:5])
        facts.append(
            _fact(
                "operator_fallbacks",
                f"{len(ops)} operator fallback event(s) to the CPU were recorded; "
                f"first operators: {shown or 'not named'}.",
                "events.jsonl",
                count=len(ops),
                first_operators=names[:5],
            )
        )
    else:
        facts.append(
            _fact(
                "operator_fallbacks",
                "No operator fallback events to the CPU were recorded (only those the "
                "framework reported are counted).",
                "events.jsonl",
                count=0,
                first_operators=[],
            )
        )
    return _section(facts, skipped, backend=name, status=status, verified=status == "confirmed")


# --- declared metrics, validation and curves ---------------------------------

NOTHING_DECLARED = "no metric has a declared direction"
NOTHING_DECLARED_SENTENCE = (
    "No metric has a declared direction, so best values and the checkpoint check could not "
    "be assessed. A script declares one with run.declare_metric(name, 'min' or 'max')."
)


def _checkpoint_check(
    reader: RunReader,
    step: int,
    primary: str | None = None,
    series: dict[str, list[tuple[int, float, float]]] | None = None,
) -> dict[str, Any]:
    """Whether a checkpoint exists at `step`, by the manifest and the files named in it."""
    source = "checkpoints/manifest.jsonl"
    live = reader.checkpoints()
    directory = reader.paths.checkpoints_dir

    def on_disk(entry: dict[str, Any]) -> bool:
        path = directory / entry["file"]
        return path.is_file() and ("size" not in entry or path.stat().st_size == entry["size"])

    here = [e for e in live if e.get("step") == step]
    if here and any(on_disk(e) for e in here):
        entry = next(e for e in here if on_disk(e))
        return {
            "text": f"A checkpoint exists at step {step}: {data(entry['file'])}.",
            "source": source,
            "exists": True,
            "step": step,
            "file": entry["file"],
        }
    history = saves(read_jsonl(reader.paths.checkpoint_manifest))
    was_saved = any(r.get("step") == step for r in history)
    present = [e for e in live if on_disk(e)]
    nearest = min(
        present, key=lambda e: (abs(e.get("step", 0) - step), e.get("step", 0)), default=None
    )
    damaged = [e for e in live if (directory / e["file"]).is_file() and not on_disk(e)]
    if here and here[0] in damaged:
        entry = here[0]
        size = (directory / entry["file"]).stat().st_size
        text = (
            f"The checkpoint {data(entry['file'])} is damaged: "
            f"{size} bytes, recorded as {entry['size']}."
        )
    elif here:
        text = (
            f"The checkpoint at step {step}, {data(here[0]['file'])}, is listed in the "
            "manifest but is not on disk."
        )
    elif was_saved:
        text = (
            f"The checkpoint saved at step {step} is no longer there: by default only the "
            "newest few are kept (the setting checkpoints.best_metric keeps the best)."
        )
    elif history:
        text = f"No checkpoint was saved at step {step}."
    else:
        text = f"No checkpoint exists at step {step}: the run recorded no checkpoints."
    candidates = [e for e in live if (directory / e["file"]).is_file()]
    candidate = min(
        candidates, key=lambda e: (abs(e.get("step", 0) - step), e.get("step", 0)), default=None
    )
    if candidate in damaged and candidate not in here:
        size = (directory / candidate["file"]).stat().st_size
        text += (
            f" The checkpoint {data(candidate['file'])} is damaged: "
            f"{size} bytes, recorded as {candidate['size']}."
        )
    if nearest is not None:
        nearest_step = nearest.get("step")
        text += f" The nearest one is at step {nearest_step}: {data(nearest['file'])}."
        if primary and series and primary in series and nearest_step is not None:
            at_nearest = [
                p[2] for p in series[primary] if p[0] == nearest_step and math.isfinite(p[2])
            ]
            if at_nearest:
                text += f" At that step, {data(primary)} was {num(at_nearest[-1])}."
    elif history:
        pulled = reader.launch().get("pulled_from") if reader.is_imported() else None
        not_copied = [entry for entry in live if not (directory / entry["file"]).is_file()]
        if pulled and not_copied:
            text += (
                f" {len(not_copied)} checkpoint(s) are recorded but were not copied by the pull; "
                "this copy does not hold them (`tt pull --checkpoints` copies them)."
            )
            source += "; launch.json"
        else:
            text += " No intact checkpoint file remains."
    return {
        "text": text,
        "source": source,
        "exists": False,
        "step": step,
        "was_saved": was_saved,
        "nearest": {"step": nearest.get("step"), "file": nearest["file"]} if nearest else None,
    }


def _declared(
    reader: RunReader,
    declared: dict[str, Any],
    series: dict[str, list[tuple[int, float, float]]],
) -> dict[str, Any]:
    facts: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    metrics = declared["metrics"]
    if not metrics:
        facts.append(
            _fact(
                "nothing_declared", NOTHING_DECLARED_SENTENCE, "declarations.json", declared=False
            )
        )
        skipped.append(_skip("declared.best_values", NOTHING_DECLARED))
        skipped.append(_skip("declared.checkpoint", NOTHING_DECLARED))
        return _section(facts, skipped, task=declared["task"], primary=None, metrics={})
    out: dict[str, Any] = {}
    ran = False
    for name, entry in metrics.items():
        points = series.get(name, [])
        if not points:
            skipped.append(
                _skip(
                    "declared.best_values", "the metric was declared but never logged", metric=name
                )
            )
            out[name] = {
                **{k: v for k, v in entry.items() if k != "source"},
                "declared_by": entry["source"],
                "points": 0,
                "first": None,
                "last": None,
                "best": None,
                "last_minus_best": None,
                "reason": "the metric was declared but never logged",
            }
            continue
        first, last = points[0], points[-1]
        found = best_declared(reader, name)
        record = {
            **{k: v for k, v in entry.items() if k != "source"},
            "declared_by": entry["source"],
            "points": len(points),
            "first": {"value": first[2], "step": first[0]},
            "last": {"value": last[2], "step": last[0]},
            "best": {"value": found["value"], "step": found["step"]} if found else None,
            "last_minus_best": None,
        }
        sentence = f"{data(name)} ({entry['direction']}): first {num(first[2])} at step {first[0]}"
        if found:
            ran = True
            sentence += f", best {num(found['value'])} at step {found['step']}"
        else:
            skipped.append(
                _skip("declared.best_values", "the metric has no finite value", metric=name)
            )
            sentence += ", no finite value to call best"
        sentence += f", last {num(last[2])} at step {last[0]}"
        if found and math.isfinite(last[2]):
            gap = last[2] - found["value"]
            record["last_minus_best"] = gap
            sentence += f"; last minus best is {num(gap)}"
        sentence += "."
        facts.append(_fact("metric", sentence, SCALARS, metric=name, **record))
        out[name] = record
    if not ran and not any(s["check"] == "declared.best_values" for s in skipped):
        skipped.append(_skip("declared.best_values", "no declared metric was logged"))

    primary = declared["primary"] if declared["primary"] in metrics else None
    if primary is None:
        skipped.append(
            _skip(
                "declared.checkpoint",
                "no primary metric is declared, so there is no best step to look for a "
                "checkpoint at; declare one with run.declare_metric(..., primary=True)",
            )
        )
    elif out.get(primary, {}).get("best") is None:
        skipped.append(
            _skip(
                "declared.checkpoint",
                f"the primary metric {data(primary)} has no best value",
                metric=primary,
            )
        )
    else:
        check = _checkpoint_check(reader, out[primary]["best"]["step"], primary, series)
        text = f"For the primary metric {data(primary)}: " + check.pop("text")
        source = check.pop("source")
        facts.append(_fact("checkpoint", text, source, metric=primary, **check))
    return _section(facts, skipped, task=declared["task"], primary=declared["primary"], metrics=out)


def _validation(
    declared: dict[str, Any], series: dict[str, list[tuple[int, float, float]]]
) -> dict[str, Any]:
    facts: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    metrics = declared["metrics"]
    splits = {name: m["split"] for name, m in metrics.items() if m["split"]}
    if not splits:
        skipped.append(
            _skip(
                "validation.logged",
                "no metric declares a split, so it cannot tell which metrics are validation "
                "metrics (it does not infer them from names); declare one with "
                "run.declare_metric(name, direction, split='val')",
            )
        )
        return _section(facts, skipped, validation_metrics=[], evaluations=None)
    held = [name for name, split in splits.items() if split in ("val", "test")]
    if not held:
        listed = ", ".join(sorted(set(splits.values())))
        facts.append(
            _fact(
                "validation",
                f"No metric is declared with split val or test; the declared splits are: {listed}.",
                "declarations.json",
                validation_metrics=[],
                evaluations=0,
            )
        )
        return _section(facts, skipped, validation_metrics=[], evaluations=0)
    logged = {name: series.get(name, []) for name in held}
    steps = sorted({p[0] for points in logged.values() for p in points})
    unlogged = [name for name, points in logged.items() if not points]
    for name in unlogged:
        facts.append(
            _fact(
                "validation_metric",
                f"{data(name)} is declared with split {splits[name]} and was never logged.",
                SCALARS,
                metric=name,
                split=splits[name],
                points=0,
            )
        )
    for name, points in logged.items():
        if points:
            facts.append(
                _fact(
                    "validation_metric",
                    f"{data(name)} (split {splits[name]}) was logged {len(points)} time(s).",
                    SCALARS,
                    metric=name,
                    split=splits[name],
                    points=len(points),
                )
            )
    facts.append(
        _fact(
            "evaluations",
            f"{len(steps)} evaluation step(s) logged a val or test metric."
            if steps
            else "No val or test metric was logged; no validation metric was recorded.",
            SCALARS,
            evaluations=len(steps),
            steps=steps,
        )
    )
    return _section(facts, skipped, validation_metrics=held, evaluations=len(steps))


def last_quarter(points: list[tuple[int, float, float]]) -> dict[str, Any] | None:
    """Change over the last quarter of a metric's finite points, or None under four points.

    With n finite points and k = max(1, n // 4), it is the last value minus the
    value k points before it.
    """
    finite = [p for p in points if math.isfinite(p[2])]
    n = len(finite)
    if n < 4:
        return None
    k = max(1, n // 4)
    start, end = finite[-1 - k], finite[-1]
    return {
        "points": n,
        "window_points": k,
        "from_step": start[0],
        "from_value": start[2],
        "to_step": end[0],
        "to_value": end[2],
        "change": end[2] - start[2],
    }


# A declared metric that logged one exact value over a long stretch. A model that marks
# nothing scores a Dice of exactly 0 at every evaluation, and its first, best and last values
# hide how long it took to start. The limits keep it silent where it would be noise:
# - ten points at least: shorter runs are smoke tests or the first epochs of one, where a metric
#   that has not moved yet is expected;
# - a stretch of five points and at least a quarter of them: a rounded, counted or thresholded
#   metric is often equal for two or three evaluations, and over a hundred it may be for twenty;
# - exact equality of finite values: a value that changed in its ninth digit moved, and
#   non-finite ones are reported under numbers;
# - a stretch where the finite values begin, or at the metric's worst value: a model that marks
#   nothing after one lucky first evaluation is at a Dice's worst. Other values held later in a
#   run are how an accuracy over a few validation examples looks once the learning rate has
#   decayed, or a best-so-far metric between improvements, and last minus best shows one held
#   under the best to the end; an accuracy of 1 or a count of 0 held to the end got there.
# Only metrics with a declared direction are looked at, so a learning rate or an epoch count
# that stays put is never reported.
CONSTANT_MIN_POINTS = 10
CONSTANT_MIN_STRETCH = 5


def _constant(
    name: str, points: list[tuple[int, float, float]], direction: str
) -> tuple[dict[str, Any], str] | None:
    """The longest stretch at one exact finite value worth reporting (see above), and its text."""
    n = len(points)
    finite = [p[2] for p in points if math.isfinite(p[2])]
    if n < CONSTANT_MIN_POINTS or not finite:
        return None
    worst = min(finite) if direction == "max" else max(finite)
    first = next(i for i, p in enumerate(points) if math.isfinite(p[2]))
    found: tuple[int, int] | None = None
    start = 0
    for end in range(1, n + 1):
        value = points[start][2]
        if end < n and points[end][2] == value:
            continue
        if (
            math.isfinite(value)
            and end - start >= CONSTANT_MIN_STRETCH
            and 4 * (end - start) >= n
            and (start == first or value == worst)
            and (found is None or end - start > found[1] - found[0])
        ):
            found = (start, end)
        start = end
    if found is None:
        return None
    start, end = found
    # -0.0 equals 0.0, so either may begin the stretch, and the sign of the first is an accident.
    count, value = end - start, points[start][2] + 0.0
    record = {
        "metric": name,
        "value": value,
        "count": count,
        "of": n,
        "from_step": points[start][0],
        "to_step": points[end - 1][0],
    }
    if count == n:
        where = f"at all {n} points"
    elif start == 0:
        where = f"for the first {count} of {n} points"
    elif end == n:
        where = f"for the last {count} of {n} points"
    else:
        where = f"for {count} consecutive points of {n}"
    text = (
        f"{data(name)} was exactly {num(value)} {where}, "
        f"steps {record['from_step']} to {record['to_step']}."
    )
    return record, text


def _base(name: str, split: str) -> str:
    """A metric's name without its own declared split as a prefix (`val/loss` is `loss`)."""
    for prefix in (f"{split}/", f"{split}_"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _curves(
    reader: RunReader,
    declared: dict[str, Any],
    series: dict[str, list[tuple[int, float, float]]],
) -> dict[str, Any]:
    facts: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    metrics = declared["metrics"]
    quarter: dict[str, Any] = {}
    if not metrics:
        skipped.append(_skip("curves.last_quarter", NOTHING_DECLARED))
        skipped.append(_skip("curves.split_gap", NOTHING_DECLARED))
        return _section(facts, skipped, constant=[], last_quarter={}, split_gaps=[])
    constant = []
    for name in sorted(metrics, key=lambda name: name != declared["primary"]):
        stretch = _constant(name, series.get(name, []), metrics[name]["direction"])
        if stretch is not None:
            constant.append(stretch[0])
            facts.append(_fact("constant", stretch[1], SCALARS, **stretch[0]))
    partial = []
    for name in metrics:
        points = series.get(name, [])
        change = last_quarter(points)
        if change is None:
            finite = sum(1 for p in points if math.isfinite(p[2]))
            partial.append(
                _skip(
                    "curves.last_quarter",
                    f"{finite} finite point(s); at least four are needed",
                    metric=name,
                )
            )
            continue
        quarter[name] = change
        facts.append(
            _fact(
                "last_quarter",
                f"{data(name)}: over the last {change['window_points']} of "
                f"{change['points']} points the value went from {num(change['from_value'])} at "
                f"step {change['from_step']} to {num(change['to_value'])} at step "
                f"{change['to_step']}, a change of {num(change['change'])}.",
                SCALARS,
                metric=name,
                **change,
            )
        )
    skipped.extend(partial)

    gaps = []
    by_base: dict[str, dict[str, str]] = {}
    for name, entry in metrics.items():
        if entry["split"] in ("train", "val"):
            by_base.setdefault(_base(name, entry["split"]), {}).setdefault(entry["split"], name)
    for _, pair in sorted(by_base.items()):
        if len(pair) != 2:
            continue
        train, val = pair["train"], pair["val"]
        if metrics[train]["reduction"] != metrics[val]["reduction"]:
            skipped.append(
                _skip(
                    "curves.split_gap",
                    f"{data(train)} and {data(val)} declare different reductions, so their "
                    "values are not on one footing",
                )
            )
            continue
        if metrics[train]["direction"] != metrics[val]["direction"]:
            skipped.append(
                _skip(
                    "curves.split_gap",
                    f"{data(train)} and {data(val)} declare different directions",
                )
            )
            continue
        t_points, v_points = series.get(train, []), series.get(val, [])
        if not t_points or not v_points:
            skipped.append(
                _skip(
                    "curves.split_gap", f"{data(train if not t_points else val)} was never logged"
                )
            )
            continue
        gap_last = v_points[-1][2] - t_points[-1][2]
        record: dict[str, Any] = {
            "train": train,
            "val": val,
            "reduction": metrics[train]["reduction"],
            "last": {
                "train": t_points[-1][2],
                "train_step": t_points[-1][0],
                "val": v_points[-1][2],
                "val_step": v_points[-1][0],
                "val_minus_train": gap_last,
            },
            "at_val_best": None,
        }
        reduction = (
            ""
            if metrics[train]["reduction"]
            else " (neither metric says how it was averaged, so the two may not be comparable)"
        )
        text = (
            f"{data(val)} minus {data(train)}{reduction}: at the last values "
            f"{num(v_points[-1][2])} (step {v_points[-1][0]}) minus {num(t_points[-1][2])} "
            f"(step {t_points[-1][0]}) is {num(gap_last)}"
        )
        found = best_declared(reader, val)
        if found:
            at = [p for p in t_points if p[0] == found["step"]]
            if at:
                gap_best = found["value"] - at[-1][2]
                record["at_val_best"] = {
                    "step": found["step"],
                    "val": found["value"],
                    "train": at[-1][2],
                    "val_minus_train": gap_best,
                }
                text += (
                    f"; at the step of the best {data(val)} ({found['step']}) "
                    f"{num(found['value'])} minus {num(at[-1][2])} is {num(gap_best)}"
                )
            else:
                skipped.append(
                    _skip(
                        "curves.split_gap",
                        f"{data(train)} was not logged at step {found['step']}, the best step of "
                        f"{data(val)}",
                        metric=train,
                    )
                )
        text += "."
        gaps.append(record)
        facts.append(_fact("split_gap", text, SCALARS, **record))
    if not gaps and not any(s["check"] == "curves.split_gap" for s in skipped):
        skipped.append(
            _skip(
                "curves.split_gap",
                "no two declared metrics share a name under the train and val splits "
                "(for example train/loss with split train and val/loss with split val)",
            )
        )
    return _section(facts, skipped, constant=constant, last_quarter=quarter, split_gaps=gaps)


# --- step time --------------------------------------------------------------


def _step_time(reader: RunReader) -> dict[str, Any]:
    facts: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    timing = timing_breakdown(reader)
    steps = timing.get("profiled_steps", 0) if timing else 0
    total = timing.get("total") if timing else None
    if not steps or not total or total <= 0:
        skipped.append(
            _skip(
                "step_time.breakdown",
                "not recorded: the run has no profiled steps in metrics/timing.jsonl",
            )
        )
        return _section(facts, skipped, recorded=False)
    phases = timing["phases"]
    parts = {
        "data": timing["data"],
        "transfer": phases.get("transfer"),
        "compute": phases.get("compute"),
    }
    for name, seconds in phases.items():
        # A phase the script named `data` or `other` is not taken for the tracker's own,
        # nor given a name another phase has.
        label = f"{name} (phase)" if name in ("data", "other") else name
        while label != name and label in phases:
            label += " (phase)"
        parts[label] = seconds
    parts["other"] = timing["other"]
    shares = {k: (v / total if v is not None else None) for k, v in parts.items()}
    pieces = [
        f"{k} {100 * s:.1f}%"
        for k, s in shares.items()
        if s is not None and (k != "other" or s > 0)
    ]
    text = (
        f"Mean step time is {total * 1000:.2f} ms over {steps} profiled steps: "
        + ", ".join(pieces)
        + "."
    )
    if not timing["synced"]:
        text += " The timings were not synchronised with the device."
    facts.append(
        _fact(
            "step_time",
            text,
            "metrics/timing.jsonl",
            profiled_steps=steps,
            total_s=total,
            seconds=parts,
            shares=shares,
            synced=timing["synced"],
            mixed_backends=timing.get("mixed_backends", False),
        )
    )
    return _section(facts, skipped, recorded=True)


# --- the report -------------------------------------------------------------


def diagnose(reader: RunReader) -> dict[str, Any]:
    """The report for one run: a section per topic, then what could not be assessed."""
    info = summarize(reader)
    series = reader.series()
    declared = load_declarations(reader)
    sections = {
        "completion": _completion(reader, info),
        "numbers": _numbers(series),
        "backend": _backend(reader, info),
        "declared": _declared(reader, declared, series),
        "validation": _validation(declared, series),
        "curves": _curves(reader, declared, series),
        "step_time": _step_time(reader),
    }
    skipped = [item for section in sections.values() for item in section["not_assessed"]]
    failed_checks = {item["check"] for item in skipped}
    # The two failure checks apply only to a run that failed.
    applicable = [
        c
        for c in CHECKS
        if sections["completion"]["failed"]
        or c not in ("completion.failure", "completion.failure_location")
    ]
    # A check that ran for some metrics and not others still ran. It is counted apart as
    # well: "11 of 11 checks could run" under an entry that says what one of them could
    # not assess read as a contradiction (2026-12-21).
    ran = [c for c in applicable if c not in failed_checks or _partly_ran(c, sections)]
    partly = [c for c in ran if c in failed_checks]
    result = {
        "schema": SCHEMA,
        "run": reader.id,
        **sections,
        "not_assessed": skipped,
        "checks": {"ran": len(ran), "total": len(applicable), "partly": len(partly)},
    }
    source = reader.untrusted_source()
    if source is not None:
        result["untrusted_text"] = True
        result["untrusted_source"] = source
    return result


def _partly_ran(check: str, sections: dict[str, Any]) -> bool:
    """Whether a check with a gap still produced a fact for at least one metric."""
    wanted = {
        "declared.best_values": ("declared", "metric"),
        "curves.last_quarter": ("curves", "last_quarter"),
        "curves.split_gap": ("curves", "split_gap"),
    }.get(check)
    if wanted is None:
        return False
    section, fact_id = wanted
    return any(
        f["id"] == fact_id and (check != "declared.best_values" or f.get("best") is not None)
        for f in sections[section]["facts"]
    )
