"""Write wrong values into an imported run's files, one at a time, and look for crashes.

A run brought in by `tt import` or `tt pull` can hold any JSON, and what reads it must read
what it can and show the rest as not recorded. `build` records two small runs with the SDK,
exports one with its checkpoints and imports it back. `run` then writes each of eleven kinds
of wrong value into each of about 450 places in the imported run's files: text, a whole
number, one too large for a float, 1e309 (read as infinity), 1e20 (finite, but no date), a
list, an object, null, true, a list nested 100,000 levels deep (more than the JSON parser
can take where its stack is small), and nothing
(the key, list item, record or file taken away). The places are each JSON file whole and
every key in it to three levels (four in provenance.json), and of a list its first and last
item; in a JSON lines file, the same in one record of each event type, one checkpoint record
of each shape, and the first and the last record of the others.

For each case the index is built from nothing, as `tt serve` builds it when it starts, 22
commands and 13 endpoints read the run, and the file is put back. A crash is:

- an exception that escapes a command, an endpoint or the index;
- an exception given to a command's own error handling, unless the command documents it
  (a refusal, a read error, a run that is not found or is ambiguous);
- an "unexpected error" line or a traceback on stderr, or a crash log in the store;
- the run left out of `tt ls` or of the index;
- an answer of 500 or more.

The untouched runs are tried first: there every command must exit with 0 and print nothing
on stderr, and every endpoint must answer 200. `tt repro` may answer 1, as it does for a run
that recorded uncommitted changes with no patch of them.

    pixi run --frozen python scripts/crafted_runs.py build BASE
    pixi run --frozen python scripts/crafted_runs.py run BASE OUT.jsonl
    pixi run --frozen python scripts/crafted_runs.py summary OUT.jsonl

BASE must be a new or empty folder, or one that `build` made, which it replaces. The whole
run, 4,939 cases, took six minutes with twelve workers on a 16-core Linux machine.
`--files a,b` and `--values a,b` keep to some (named as in JSON_FILES, JSONL_FILES and VALUES
below), `--stride K` tries every Kth case, and `--workers N` sets the number of processes;
with 1 the cases are tried in this one. The first line of OUT.jsonl says what was tried, and
each further line is one crash, in the order of the cases whatever the number of workers.
`summary` groups the crashes by the line of code that raised them, and ends with a count for
each read path.

Everything is written below BASE: the store (TT_HOME), the settings (TT_CONFIG_DIR) and a
copy of the store for each worker. TT_OFFLINE is set, and the machine, code, environment and
command line the runs record are invented, so the places are the same in any shell. The
endpoints need fastapi and httpx, which the default pixi environment has; without them only
the commands and the index are tried, and the output and the summary say so.

Not covered: two wrong values at once; records and keys the two runs do not write, such as
other event types; values of the right type that are wrong in size or meaning; the other
run's files; `tt import` and `tt pull` themselves; commands that change or start a run; and
how the dashboard renders what the endpoints answer.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import multiprocessing
import os
import platform
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any
from unittest import mock

# Each kind of wrong value, as the JSON text written in its place. None takes the place away.
VALUES: dict[str, str | None] = {
    "str": '"x"',
    "int": "7",
    "huge_int": "1" + "0" * 400,
    "inf_float": "1e309",
    # Finite, so it passes a check for infinity, but too large for any date.
    "no_date": "1e20",
    "list": "[1]",
    "object": '{"x": 1}',
    "null": "null",
    "true": "true",
    "deep": "[" * 100_000 + "]" * 100_000,
    "absent": None,
}
ANALYSIS = "units-step6"
JSON_FILES = [
    "run.json", "status.json", "provenance.json", "launch.json", "declarations.json",
    "grid.json", "config.json", f"analysis/{ANALYSIS}.json",
]  # fmt: skip
JSONL_FILES = [
    "events.jsonl", "lineage.jsonl", "metrics/scalars.jsonl", "metrics/system.jsonl",
    "metrics/timing.jsonl", "annotations.jsonl", "checkpoints/manifest.jsonl",
    "artifacts/manifest.jsonl", "analysis/manifest.jsonl",
]  # fmt: skip
# {a} is the crafted run, {b} the other one, {name} the analysis result, and {out} a folder
# for the commands that write.
COMMANDS = [
    "ls", "ls --json", "show {a}", "show {a} --json", "status {a}", "metrics {a}",
    "metrics {a} val/*", "logs {a}", "compare {a} {b}", "report {a} {b} -o {out}",
    "diagnose {a}", "verify {a}", "repro {a}", "energy {a}", "energy {a} --json",
    "analyses {a}", "analyses {a} {name}", "logs {a} --traceback",
    "log-entry {a} --baseline {b} -o {out}", "trace {a}", "validate {a}",
    "export {a} -o {out}/bundle.zip",
]  # fmt: skip
ENDPOINTS = [
    "/api/runs", "/api/runs/{a}", "/api/runs/{a}/metrics", "/api/runs/{a}/system",
    "/api/runs/{a}/energy", "/api/compare?runs={a},{b}", "/api/runs/{a}/analysis",
    "/api/runs/{a}/analysis/{name}", "/api/runs/{a}/timing", "/api/runs/{a}/lineage",
    "/api/runs/{a}/verify", "/api/runs/{a}/repro", "/api/projects",
]  # fmt: skip
# How the read paths are named in the output, the same whatever the runs' ids.
LABELS = {"a": "A", "b": "B", "name": "NAME", "out": "OUT"}
NO_SERVER = (
    "fastapi or httpx cannot be imported: the endpoints were not tried, only the commands"
    " and the index"
)
SENTINEL = "\u0000crafted\u0000"

BACKEND = {
    "backend": "cuda", "framework": "torch 2.5", "device": "cuda:0",
    "device_name": "Invented GPU", "requested": "auto", "selected_by": "auto",
    "capabilities": {
        "fp32": True, "device_checked": "cuda:0", "bf16": True, "bf16_native": False,
        "errors": {},
    },
}  # fmt: skip
# Recorded in place of what the SDK finds, which depends on the shell the build runs in: a
# variable such as CUDA_VISIBLE_DEVICES, or an interpreter outside pixi, would add or take
# away a place. These have the shape a run started with pixi records.
INVENTED = {
    "command": {"argv": ["train.py", "--lr", "0.001"], "entry": "train.py", "cwd_in_repo": None},
    "environment": {
        "python": "3.12.0", "freeze_sha256": "d" * 64, "kind": "pixi", "name": "default",
        "lock_sha256": "e" * 64, "fingerprint": "f" * 12,
    },
    "env_vars": {"PIXI_ENVIRONMENT_NAME": "default", "TT_OFFLINE": "1", "TT_PROJECT_DIR": ""},
}  # fmt: skip


def environment(base: Path, home: Path) -> None:
    """Point the tracker at a store and settings below BASE, offline."""
    for name in [name for name in os.environ if name.startswith("TT_")]:
        del os.environ[name]
    os.environ.update(
        TT_HOME=str(home),
        TT_CONFIG_DIR=str(base / "config"),
        TT_PROJECT_DIR="",
        TT_OFFLINE="1",
        # The code the runs record, as a launcher reports it outside a checkout; and a
        # checkout around BASE is not looked for, or its commit and changes would be.
        REAPOCH_LAUNCH_GIT_COMMIT="1" * 40,
        REAPOCH_LAUNCH_GIT_DIRTY="true",
        GIT_CEILING_DIRECTORIES=str(base),
    )


def invent_hardware(home: Path) -> None:
    """Describe an invented machine in the store's cache, so that the real one is not asked."""
    from training_tracker._util import atomic_write_json, now
    from training_tracker.probes.hardware import hardware_fingerprint

    info: dict[str, Any] = {
        "os": f"{platform.system()} (invented)",
        "os_family": platform.system(),
        "machine": "x86_64",
        "cpu": "Invented CPU (crafted runs)",
        "cpu_cores": 4,
        "cpu_threads": 8,
        "ram_gb": 16,
    }
    info["fingerprint"] = hardware_fingerprint(info)
    # The cache is believed for a day, so each worker writes it again, however old BASE is.
    atomic_write_json(home / "cache" / "hardware.json", {**info, "_cached_at": now()})


# --- build ------------------------------------------------------------------------------


def build(base: Path) -> None:
    """Make BASE: a store with a run of this machine's and one brought in by `tt import`."""
    if base.exists() and any(base.iterdir()):
        if not (base / "targets.json").is_file():
            sys.exit(f"{base} is not empty and was not made by this script: name a new folder")
        shutil.rmtree(base)
    home = base / "home"
    (base / "config").mkdir(parents=True)
    (base / "config" / "config.toml").write_text(
        "[capture]\ntelemetry = false\npackages = false\nhost_details = false\n"
        'timing_every = 2\n\n[energy]\nregion = "ARG"\n\n'
        '[checkpoints]\nbest_metric = "val/loss"\nmode = "min"\nkeep_last = 3\n',
        encoding="utf-8",
        newline="\n",
    )
    environment(base, home)
    invent_hardware(home)
    (base / "work").mkdir()
    os.chdir(base / "work")

    import training_tracker as tt
    from training_tracker._util import atomic_write_json, read_json
    from training_tracker.store.analysis import save_result
    from training_tracker.store.bundle import export_run, import_run
    from training_tracker.store.reader import RunReader

    def train(run: Any, first: int, last: int, offset: float) -> int:
        step = first - 1
        for epoch in range(first // 2 + 1, last // 2 + 1):
            for _ in run.timed(range(2)):
                with run.phase("compute"):
                    time.sleep(0.001)
                step += 1
                loss = 1.0 / (step + offset)
                run.log({"train/loss": loss, "train/acc": 1 - loss}, step=step)
            run.log({"val/loss": loss * 1.1, "epoch": epoch}, step=step)
            run.checkpoints.save({"w": [epoch]}, step=step, metrics={"val/loss": loss * 1.1})
        return step

    def record(name: str, offset: float, resumed: bool, parent: Path | None = None) -> Path:
        config = {"lr": 0.001 + offset, "epochs": 4, "model": {"width": 8}, "seed": 1}
        run = tt.init(
            project="survey",
            config=config,
            name=name,
            tags=["fuzz"],
            question="does it learn?",
            prediction="loss falls",
            argv=[],
        )
        run.declare_task("regression")
        run.declare_metric("val/loss", "min", split="val", primary=True)
        run.declare_metric("train/acc", "max", split="train")
        run.register_backend(BACKEND)
        run.record_seed(1, ["python"])
        run.data_selection("digits", "subset", 100, 1000, seed=1)
        if parent is not None:
            # Writes lineage.jsonl: a parent run and a checkpoint of it.
            run.use_run(parent.name)
            run.use_checkpoint(parent / "checkpoints" / "step-000000006.pkl")
        gpu = {"status": "fits", "needed_low_bytes": 1e9, "free_bytes": 8e9}
        run.event("preflight", report={"resources": {"gpu": gpu}, "mode": "refuse"})
        step = train(run, 1, 6, offset)
        run.log({"train/loss": float("nan")}, step=step)
        run.event("op_cpu_fallback", op="aten::foo")
        run.event("backend_fallback", requested="rocm", used="cuda")
        card = {"measured_peak_bytes": 2e9, "estimated_low_bytes": 1e9}
        card.update(estimated_high_bytes=3e9, source="gpu/vram_used_mb")
        run.event(
            "preflight_comparison",
            estimated_allocator_bytes=1e9,
            measured_peak_bytes=1.2e9,
            allocator_measured_to_estimated_ratio=1.2,
            source="gpu/torch_peak_mb against allocator_bytes",
            card=card,
        )
        sample = Path("sample.txt")
        sample.write_text("an artifact\n", encoding="utf-8", newline="\n")
        run.log_artifact(sample, kind="text", step=step)
        root = run.dir
        run.finish()
        if resumed:
            # A second session from the last checkpoint, with another learning rate, and the
            # events the readers look for that a short run does not write.
            os.environ["TT_RESUME_FROM"] = root.name
            try:
                run = tt.init(project="survey", config={**config, "lr": 0.002}, argv=[])
            finally:
                del os.environ["TT_RESUME_FROM"]
            run.register_backend(BACKEND)
            run.event("stop_requested", kind="step", source="dashboard")
            run.event("stop_cancelled")
            run.event(
                "preflight_refused",
                resources={"gpu": {"status": "does not fit", "needed_low_bytes": 9e9}},
                suggestions=["batch 8"],
            )
            run.event("oom", message="out of memory", phase="train")
            run.event(
                "exception",
                message="boom",
                traceback='Traceback (most recent call last):\n  File "train.py", line 1\n',
            )
            run.event("environment_changed", previous="pixi:a", current="pixi:b")
            train(run, 7, 8, offset)
            run.finish()
        reader = RunReader(root)
        # What a run on a GPU records beside what the SDK wrote above: system samples,
        # status peaks, and the code, data and hardware sections a repository gives.
        events = reader.events()
        start = next(e["t"] for e in events if e["type"] == "run_start")
        end = next(e["t"] for e in events if e["type"] == "run_end")
        with open(reader.paths.system, "a", encoding="utf-8", newline="\n") as handle:
            for index in range(6):
                m = {"gpu/power_w": 100.0 + index, "gpu/util": 50.0, "cpu/util": 10.0}
                m.update({"proc/rss_mb": 100.0, "gpu/vram_used_mb": 900.0})
                t = start + (end - start) * index / 5
                handle.write(json.dumps({"t": t, "m": m, "sensor": "gpu_nvml"}) + "\n")
        status = read_json(reader.paths.status_json)
        status["peaks"] = {"cpu/util": 50.0, "gpu/power_w": 120.0, "gpu/util": 90.0}
        status["exit_code"] = 0
        atomic_write_json(reader.paths.status_json, status)
        provenance = read_json(reader.paths.provenance_json)
        provenance["code"].update(
            branch="main",
            changed_files=1,
            patch_sha256="a" * 64,
            untracked_count=1,
            untracked_sha256="b" * 64,
        )
        provenance["datasets"] = {
            "digits": {"files": 3, "bytes": 1234, "sha256": "c" * 64, "method": "stat"}
        }
        provenance["hardware"].update(gpu="Invented GPU", gpu_driver="1.0", gpu_pci_id="10de:0000")
        provenance.update(INVENTED)
        # Read as no change of backend; there so that it is replaced too.
        provenance["backend_history"] = []
        atomic_write_json(reader.paths.provenance_json, provenance)
        return root

    other = record("other", 0.5, False)
    time.sleep(1.1)  # a run's id is to the second: the next run needs another
    crafted = record("crafted", 0.0, True, other)
    save_result(
        crafted,
        "units",
        ANALYSIS,
        {
            "summary": "two units never fire",
            "dead": 2,
            "rows": [{"unit": 1, "rate": 0.0}],
            "blocks": [
                {"type": "tiles", "items": [{"label": "dead", "value": 2}]},
                {"type": "table", "columns": ["unit", "rate"], "rows": [[1, 0.0]]},
            ],
        },
        title="Dead units",
        step=6,
        checkpoint="step-000000006.pkl",
        params={"threshold": 0.0},
        seconds=1.0,
        backend="cuda",
    )
    # What `tt run` records when host details are off; the import below moves the command.
    meta = read_json(crafted / "run.json")
    launch = {key: meta.get(key) for key in ("created", "project", "name", "group", "tags")}
    launch.update(
        question=meta.get("question"),
        prediction=meta.get("prediction"),
        baseline=None,
        command=["python", "train.py", "lr=0.001"],
        backend="auto",
        strict_device=False,
        environment={"kind": "current", "name": None},
        relaunchable=False,
    )
    atomic_write_json(crafted / "launch.json", launch)
    bundle = export_run(RunReader(crafted), base / "crafted.zip", include_checkpoints=True)
    shutil.rmtree(crafted)
    imported = import_run(bundle, home)
    # As `tt pull` marks a run it copied from a remote.
    launch = read_json(imported.paths.launch_json)
    atomic_write_json(imported.paths.launch_json, {**launch, "pulled_from": "colab"})
    atomic_write_json(base / "ids.json", {"crafted": imported.id, "other": RunReader(other).id})
    targets = list_targets(imported.paths.root)
    atomic_write_json(base / "targets.json", targets)
    print(f"built {base}: {len(targets)} places in the files of the imported run {imported.id}")


def _paths(value: Any, depth: int = 3) -> list[list[Any]]:
    """The whole value and every key down to `depth` levels; of a list, its first and last item."""
    found: list[list[Any]] = [[]]
    if depth == 0 or not isinstance(value, (dict, list)):
        return found
    ends = sorted({0, len(value) - 1}) if value else []
    items = value.items() if isinstance(value, dict) else [(i, value[i]) for i in ends]
    for key, inner in items:
        found += [[key, *rest] for rest in _paths(inner, depth - 1)]
    return found


def list_targets(root: Path) -> list[dict[str, Any]]:
    """The places in a run's files that each value is written into, one case at a time."""
    targets = []
    for name in JSON_FILES:
        path = root / name
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            depth = 4 if name == "provenance.json" else 3
            targets += [{"file": name, "line": None, "path": p} for p in _paths(data, depth)]
    for name in JSONL_FILES:
        path = root / name
        if not path.is_file():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        chosen: dict[Any, int] = {}
        for index, line in enumerate(lines):
            record = json.loads(line)
            # One record of each kind: events by type, checkpoint records by the keys they
            # hold, and of the other files the first and the last record.
            if name == "events.jsonl":
                kind = record.get("type")
            elif name == "checkpoints/manifest.jsonl":
                kind = tuple(sorted(record))
            else:
                kind = "first" if index == 0 else "last"
            if kind == "last" or kind not in chosen:
                chosen[kind] = index
        for index in sorted(set(chosen.values())):
            record = json.loads(lines[index])
            targets += [{"file": name, "line": index, "path": p} for p in _paths(record)]
    return targets


def crafted_text(original: str, target: dict[str, Any], raw: str | None) -> str | None:
    """The file's text with the value at the target's path replaced by the JSON text `raw`.

    With `raw` None the key, list item or record is taken away, and None is returned for a
    JSON file taken away whole.
    """

    def replace(document: Any) -> str | None:
        if not target["path"]:
            return raw
        holder = document
        for key in target["path"][:-1]:
            holder = holder[key]
        if raw is None:
            del holder[target["path"][-1]]
            return json.dumps(document)
        # Put in as text, since json.dumps cannot write most of these values.
        holder[target["path"][-1]] = SENTINEL
        return json.dumps(document).replace(json.dumps(SENTINEL), raw)

    if target["line"] is None:
        text = replace(json.loads(original))
        return None if text is None else text + "\n"
    lines = original.splitlines()
    text = replace(json.loads(lines[target["line"]]))
    if text is None:
        del lines[target["line"]]
    else:
        lines[target["line"]] = text
    return "".join(line + "\n" for line in lines)


# --- run --------------------------------------------------------------------------------


def describe(exc: BaseException) -> dict[str, Any]:
    """The exception, and the last line of the tracker's own code that it passed through."""
    frames = traceback.extract_tb(exc.__traceback__)
    ours = [f for f in frames if "training_tracker" in f.filename.replace("\\", "/")] or frames
    found: dict[str, Any] = {
        "exc": type(exc).__name__,
        "message": " ".join(str(exc).splitlines())[:160],
    }
    if ours:
        file = ours[-1].filename.replace("\\", "/").split("training_tracker/", 1)[-1]
        found["site"] = f"{file}:{ours[-1].lineno} {ours[-1].name}"
        found["source"] = (ours[-1].line or "").strip()
    return found


def watch(stack: contextlib.ExitStack, caught: list, index_errors: list) -> None:
    """Until `stack` closes, put in `caught` each exception the CLI's error handlers are
    given, and in `index_errors` each one that the index's reading of a run raises.

    Both are caught where they happen, so their own frames tell where they came from.
    """
    from training_tracker.launcher import cli
    from training_tracker.server.indexer import Indexer

    def given(handler: Any) -> Any:
        def note(exc: BaseException, *args: Any) -> Any:
            caught.append(exc)
            return handler(exc, *args)

        return note

    def raised(method: Any) -> Any:
        def note(*args: Any) -> Any:
            try:
                return method(*args)
            except Exception as exc:
                index_errors.append(exc)
                raise

        return note

    for name in ("_handle_unexpected_error", "_handle_covered_error"):
        stack.enter_context(mock.patch.object(cli, name, given(getattr(cli, name))))
    stack.enter_context(mock.patch.object(Indexer, "_ingest", raised(Indexer._ingest)))


def command_crashes(
    main: Any, argv: list[str], home: Path, caught: list, baseline: bool = False
) -> list[dict[str, Any]]:
    """Run one command through `main`, and describe each way in which it crashed.

    `caught` is filled while it runs (see `watch`). On the untouched runs (`baseline`) any
    error counts, and so does a word on stderr.
    """
    from training_tracker.launcher.read_cli import ReadError, Refusal, lookup_error

    caught.clear()
    stdout, stderr = io.StringIO(), io.StringIO()
    code: Any = None
    found: list[dict[str, Any]] = []
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            code = main(list(argv))
        except SystemExit as exc:
            code = exc.code
        except Exception as exc:  # noqa: BLE001 - what escapes is what is looked for
            found.append({"kind": "uncaught", **describe(exc)})
    if code == 130:
        # How tt answers Ctrl+C: stop here as well, rather than go on to the next case.
        raise KeyboardInterrupt
    err = stderr.getvalue()
    for exc in caught:
        documented = isinstance(exc, (Refusal, ReadError)) or (
            isinstance(exc, LookupError) and lookup_error(exc) is not None
        )
        if baseline or not documented:
            found.append({"kind": "exception", "code": code, **describe(exc)})
    if argv[0] == "ls" and "left out" in err:
        found.append({"kind": "left-out", "code": code, "message": err[-300:]})
    if not caught and ("unexpected error" in err or "Traceback (most recent call last)" in err):
        found.append({"kind": "stderr", "code": code, "message": err[-300:]})
    # tt repro answers 1 when a run would differ from the original, as this one would: it
    # recorded uncommitted changes, as a launcher reports them, with no patch of them.
    allowed = (0, None, 1) if argv[0] == "repro" else (0, None)
    if baseline and (code not in allowed or err):
        out = stdout.getvalue()[:200]
        found.append({"kind": "baseline", "code": code, "message": err[-300:], "out": out})
    if (home / "crashes").exists():
        shutil.rmtree(home / "crashes")
        if not caught:
            found.append({"kind": "crash-log", "code": code})
    return found


def why_left_out(root: Path, as_json: bool) -> dict[str, Any]:
    """What `tt ls` met in the run at `root`, found by reading what the listing reads."""
    from training_tracker.launcher import cli
    from training_tracker.store.reader import RunReader

    reader = RunReader(root)
    try:
        reader.annotations()
        info = cli.summarize(reader)
        if as_json:
            cli._headline(reader)
        else:
            cli._ls_row(reader, info)
    except Exception as exc:  # noqa: BLE001 - any of them is the reason
        return describe(exc)
    return {}


def endpoint_crashes(get: Any, url: str, baseline: bool = False) -> list[dict[str, Any]]:
    """Ask `get` for one endpoint; what it raises, or an answer of 500 or more, is a crash."""
    try:
        response = get(url)
    except Exception as exc:  # noqa: BLE001 - the test client raises what the server raised
        return [{"kind": "http-exception", **describe(exc)}]
    if response.status_code >= 500 or (baseline and response.status_code != 200):
        return [{"kind": f"http-{response.status_code}", "message": response.text[:200]}]
    return []


def index_crashes(indexer: Any, index_errors: list) -> list[dict[str, Any]]:
    """Build the index from nothing; each run it leaves out is a crash.

    `index_errors` is filled while it runs (see `watch`): the index leaves out a run whose
    reading raised, and goes on with the others.
    """
    index_errors.clear()
    try:
        indexer.rebuild()
    except Exception as exc:  # noqa: BLE001 - one that escapes stops the server starting
        if exc not in index_errors:
            index_errors.append(exc)
    return [{"kind": "index-error", **describe(exc)} for exc in index_errors]


def worker(job: tuple[int, str, bool, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Try each case in a copy of BASE's store of this worker's own; returns the crash lines."""
    number, base_text, endpoints, cases = job
    base = Path(base_text)
    own = base / f"worker-{number}"
    if own.exists():
        shutil.rmtree(own)
    home, out = own / "home", own / "out"
    shutil.copytree(base / "home", home)
    (own / "work").mkdir()
    environment(base, home)
    invent_hardware(home)
    os.chdir(own / "work")

    from training_tracker.launcher import cli
    from training_tracker.server.indexer import Indexer

    ids = json.loads((base / "ids.json").read_text(encoding="utf-8"))
    names = {"a": ids["crafted"], "b": ids["other"], "name": ANALYSIS, "out": str(out)}
    root = home / "runs" / ids["crafted"]
    caught: list[BaseException] = []
    index_errors: list[BaseException] = []
    lines: list[dict[str, Any]] = []
    with contextlib.ExitStack() as stack:
        watch(stack, caught, index_errors)
        get = None
        if endpoints:
            from starlette.testclient import TestClient

            from training_tracker.server.app import create_app

            # The index is built by each case; the server's own polling must not run in
            # between, so it waits a day, longer than every case on one worker takes.
            app = create_app(home, poll_interval=86400.0)
            # The server answers a loopback host only, and the test client's own is not one.
            get = stack.enter_context(TestClient(app, base_url="http://127.0.0.1")).get
            indexer = app.state.indexer
        else:
            indexer = Indexer(home)
            stack.callback(indexer.close)

        def attempt(baseline: bool) -> list[dict[str, Any]]:
            found = [{"op": "index", **c} for c in index_crashes(indexer, index_errors)]
            for template in COMMANDS:
                out.mkdir(exist_ok=True)
                argv = [word.format(**names) for word in template.split()]
                for crash in command_crashes(cli.main, argv, home, caught, baseline):
                    if crash["kind"] == "left-out":
                        crash.update(why_left_out(root, "--json" in argv))
                    found.append({"op": "tt " + template.format(**LABELS), **crash})
                shutil.rmtree(out, ignore_errors=True)
            for url in ENDPOINTS if get else []:
                crashes = endpoint_crashes(get, url.format(**names), baseline)
                found += [{"op": "GET " + url.format(**LABELS), **c} for c in crashes]
            return found

        if number == 0:
            untouched = {"case": -1, "file": "-", "line": None, "path": [], "value": "pristine"}
            lines += [{**untouched, **crash} for crash in attempt(True)]
        for case in cases:
            target = case["target"]
            path = root / target["file"]
            original = path.read_bytes()
            text = crafted_text(original.decode("utf-8"), target, VALUES[case["value"]])
            if text is None:
                path.unlink()
            else:
                path.write_text(text, encoding="utf-8", newline="\n")
            try:
                found = attempt(False)
            finally:
                path.write_bytes(original)
            label = {"case": case["case"], "file": target["file"], "line": target["line"]}
            label.update(path=target["path"], value=case["value"])
            lines += [{**label, **crash} for crash in found]
    return lines


def server_extra() -> bool:
    """Whether the endpoints can be tried: the app needs fastapi, its test client httpx."""
    try:
        import fastapi  # noqa: F401
        import httpx  # noqa: F401
    except ImportError:
        return False
    return True


def run(
    base: Path, out: Path, workers: int, stride: int, files: list[str], values: list[str]
) -> None:
    """Try the cases and write OUT: a line that says what was tried, then one per crash."""
    targets = json.loads((base / "targets.json").read_text(encoding="utf-8"))
    targets = [t for t in targets if not files or t["file"] in files]
    cases = [{"target": t, "value": v} for t in targets for v in values or VALUES][::stride]
    if not cases:
        sys.exit("no case to try: the imported run has none of the files named")
    for number, case in enumerate(cases):
        case["case"] = number
    endpoints = server_extra()
    if not endpoints:
        print(NO_SERVER, flush=True)
    workers = min(workers, len(cases))
    print(f"{len(cases)} cases over {len(targets)} places; workers: {workers}", flush=True)
    jobs = [(number, str(base), endpoints, cases[number::workers]) for number in range(workers)]
    started = time.monotonic()
    if workers == 1:
        results = [worker(jobs[0])]
    else:
        # Started afresh, as Windows starts any worker: nothing is inherited from this process.
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            results = pool.map(worker, jobs)
    # In the order of the cases, so that the file does not depend on the number of workers.
    lines = sorted((line for result in results for line in result), key=lambda x: x["case"])
    tried = {"cases": len(cases), "targets": len(targets), "files": files, "values": values}
    tried.update(stride=stride, endpoints=endpoints)
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(json.dumps(line) + "\n" for line in [{"run": tried}, *lines])
    print(f"{len(lines)} crash lines in {time.monotonic() - started:.0f} s; written to {out}")


def summary(out: Path) -> None:
    """Print OUT's crash lines grouped by the line of code that raised, then by read path."""
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
    tried = lines.pop(0)["run"] if lines and "run" in lines[0] else {}
    sites: dict[str, list[dict[str, Any]]] = {}
    for line in lines:
        key = f"{line.get('exc', line['kind'])} at {line.get('site', '?')}"
        sites.setdefault(key, []).append(line)
    print(f"{len(lines)} crash lines at {len(sites)} sites, in {tried.get('cases', '?')} cases")
    for key in ("files", "values"):
        if tried.get(key):
            print(f"only the {key} {', '.join(tried[key])}")
    if tried.get("stride", 1) > 1:
        print(f"only one case in every {tried['stride']}")
    if not tried.get("endpoints", True):
        print(NO_SERVER)
    for key, found in sorted(sites.items(), key=lambda item: (-len(item[1]), item[0])):
        print(f"\n{len(found):5d}  {key}")
        print(f"       code: {found[0].get('source', '')}")
        print(f"       ops: {', '.join(sorted({line['op'] for line in found}))[:300]}")
        examples = sorted(
            {
                (line["file"], str(line["line"]), "/".join(map(str, line["path"])), line["value"])
                for line in found
            }
        )
        for example in examples[:4]:
            print(f"       e.g. {example}")
        if len(examples) > 4:
            print(f"       ... {len(examples)} cases")
    if lines:
        print("\nby read path:")
        for op, count in collections.Counter(line["op"] for line in lines).most_common():
            print(f"{count:5d}  {op}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Look for crashes in what reads a crafted run.")
    commands = parser.add_subparsers(dest="command", required=True)
    built = commands.add_parser("build", help="make BASE: a store with an imported run")
    built.add_argument("base", type=Path)
    runs = commands.add_parser("run", help="try the cases, and write one line per crash")
    runs.add_argument("base", type=Path)
    runs.add_argument("out", type=Path)
    runs.add_argument("--workers", type=int, default=4, help="processes; 1 runs in this one")
    runs.add_argument("--stride", type=int, default=1, help="try every Kth case only")
    runs.add_argument("--files", default="", help="only these files of the run, as a,b")
    runs.add_argument("--values", default="", help="only these values, as a,b")
    summed = commands.add_parser("summary", help="group the crash lines by code site")
    summed.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    # A line of code or a message may hold a character that a Windows console cannot show.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if args.command == "build":
        build(args.base.resolve())
    elif args.command == "summary":
        summary(args.out)
    else:
        files = [name for name in args.files.split(",") if name]
        values = [name for name in args.values.split(",") if name]
        unknown = sorted(set(files) - {*JSON_FILES, *JSONL_FILES}) + sorted(set(values) - {*VALUES})
        if unknown:
            parser.error(f"not a file or a value this script knows: {', '.join(unknown)}")
        if args.workers < 1 or args.stride < 1:
            parser.error("--workers and --stride take a whole number of 1 or more")
        if not (args.base / "targets.json").is_file():
            parser.error(f"{args.base} was not made by `build`")
        # In the order of the lists above, however they were given: the same cases each time.
        files = [name for name in JSON_FILES + JSONL_FILES if name in files]
        values = [name for name in VALUES if name in values]
        run(args.base.resolve(), args.out.resolve(), args.workers, args.stride, files, values)


if __name__ == "__main__":
    main()
