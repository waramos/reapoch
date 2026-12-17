"""`tt trace`, `tt verify`, `tt repro` and `tt analyze`."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from .._util import json_safe
from ..paths import tt_home
from ..store import lineage
from ..store.analysis import list_results, load_result
from ..store.compare import provenance_section
from ..store.reader import RunReader
from . import envspec
from .guard import AGENT_REFUSAL_CODE, agent_mode, require_yes


def _short(run_id: str | None) -> str:
    return run_id[-9:] if run_id else "-"


def _start(value: Any, length: int) -> str:
    """The start of a recorded hash or commit, or nothing for one that is not text.

    The value can come from someone else's bundle, where it can be any JSON value.
    """
    return value[:length] if isinstance(value, str) else ""


def _run_line(node: dict[str, Any]) -> str:
    if node.get("missing"):
        return f"run {node.get('id')} (no longer in the store)"
    commit = (_start(node.get("commit"), 10) or "no commit") + ("+" if node.get("dirty") else "")
    return (
        f"run {_short(node['id'])} {node.get('name')}  [{node.get('state')}]  "
        f"{node.get('backend') or '-'}  {commit}"
    )


def _print_ancestry(node: dict[str, Any], indent: int = 0) -> None:
    pad = "  " * indent
    if node["type"] == "model":
        missing = "  (no longer in the registry)" if node.get("missing") else ""
        print(f"{pad}model {node['name']} v{node.get('version')}{missing}")
        if node.get("from_run"):
            _print_ancestry(node["from_run"], indent + 1)
        return
    via = f"  <- {node['via']}" if node.get("via") else ""
    print(f"{pad}{_run_line(node)}{via}")
    for alias in node.get("datasets", []):
        print(f"{pad}  dataset {alias}")
    for parent in node.get("parents", []):
        _print_ancestry(parent, indent + 1)


def _print_run_trace(reader: RunReader) -> None:
    graph = lineage.lineage(reader)
    print("built from")
    _print_ancestry(lineage.ancestry(reader), 1)
    inputs = graph["inputs"]
    for dataset in inputs["datasets"]:
        print(f"  dataset {dataset['alias']}: {dataset.get('files')} files, "
              f"{_start(dataset.get('sha256'), 12)}")  # fmt: skip
    for record in inputs["declared"]:
        if record["type"] == "checkpoint":
            print(f"  checkpoint {record.get('file')}  sha256 {_start(record.get('sha256'), 12)}")
    environment = inputs["environment"]
    print(f"  environment {environment.get('kind')}:{environment.get('name')} "
          f"[{environment.get('fingerprint')}]")  # fmt: skip

    outputs = graph["outputs"]
    print("\nproduced")
    # A manifest from someone else's bundle can leave out a step, a kind or a hash.
    for entry in outputs["checkpoints"]:
        sha256 = _start(entry.get("sha256"), 12)
        print(f"  checkpoint step {entry.get('step', '-')}  {entry['file']}  {sha256}")
    for entry in outputs["artifacts"]:
        if not entry["file"].startswith("analysis/"):
            # As `tt show` counts it: an artifact without a kind in text is a file.
            kind = entry.get("kind") if isinstance(entry.get("kind"), str) else "file"
            print(f"  artifact {kind}  {entry['file']}  {_start(entry.get('sha256'), 12)}")
    for entry in outputs["analyses"]:
        print(f"  analysis {entry['kind']}  {entry['name']}")
    for model in outputs["models"]:
        print(f"  model {model['name']} v{model['version']}  (step {model.get('step')})")
    if not any(outputs.values()):
        print("  nothing recorded")

    if graph["children"]:
        print("\nused by")
        for child in graph["children"]:
            print(f"  {_run_line(child)}  (as {child['via']})")


def cmd_trace(args: argparse.Namespace) -> int:
    try:
        target = lineage.resolve(args.ref)
    except LookupError as exc:
        raise SystemExit(f"tt trace: {exc}") from None
    if target["kind"] == "run":
        reader = target["reader"]
        if args.json:
            print(json.dumps({**lineage.lineage(reader), "ancestry": lineage.ancestry(reader)},
                             default=str))  # fmt: skip
            return 0
        _print_run_trace(reader)
        return 0
    if target["kind"] == "model":
        model = target["model"]
        if args.json:
            print(json.dumps(model, default=str))
            return 0
        print(f"model {model['name']} v{model['version']}  step {model.get('step')}  "
              f"sha256 {model.get('sha256', '')[:12]}")  # fmt: skip
        print(f"  chosen by {model.get('selected_by')}")
        try:
            reader = lineage.find_run(model["run_id"])
        except LookupError:
            print(f"  from run {model.get('run_id')} (no longer in the store)")
            lin = model.get("lineage") or {}
            print(f"  recorded lineage: commit {lin.get('commit')}, backend {lin.get('backend')}, "
                  f"{lin.get('framework')}")  # fmt: skip
            return 0
        print("\nbuilt from")
        _print_ancestry(lineage.ancestry(reader), 1)
        return 0
    hits = target["hits"]
    if args.json:
        print(json.dumps({"sha256": target["sha256"], "hits": hits}, default=str))
        return 0
    print(f"sha256 {target['sha256']}")
    if not hits:
        print("  not recorded in any run or model in this store")
        return 1
    for hit in hits:
        if hit["where"] == "model":
            print(f"  model {hit['name']} v{hit['version']}  from run {_short(hit.get('run_id'))}")
        else:
            print(f"  {hit['where']} {hit['file']}  in run {_short(hit['run_id'])}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from .cli import _resolve

    reader = _resolve(args.run)
    result = lineage.verify(reader)
    if args.json:
        print(json.dumps(result))
    else:
        state = "ok" if result["ok"] else f"{len(result['problems'])} problem(s)"
        print(f"{reader.id}: {result['files_checked']} file(s) checked, {state}")
        for problem in result["problems"]:
            print(f"  {problem}")
        if result.get("not_pulled"):
            print(
                f"  {len(result['not_pulled'])} checkpoint(s) were not copied by the pull; "
                f"they are on the machine the run was pulled from ({result['pulled_from']}) "
                "if it still exists; "
                "`tt pull --checkpoints` copies them"
            )
    return 0 if result["ok"] else 1


# No comma and no `@`: PowerShell reads `32,64` as two values and `@name` as splatting.
_PLAIN_ARGUMENT = re.compile(r"[\w+=:./\\-]+", re.ASCII)


def _for_pasting(command: list[str]) -> str:
    """The command as one line that a shell reads back as the same arguments.

    The line is printed to be pasted, and for an imported run its arguments were written by
    someone else. Joined with bare spaces, an argument such as `; other-command` would run.
    """
    words = [str(word) for word in command]
    if sys.platform != "win32":
        return shlex.join(words)
    if all(_PLAIN_ARGUMENT.fullmatch(word) for word in words):
        return " ".join(words)
    # PowerShell and cmd read quotes, `$(...)`, `%NAME%` and backticks by different rules, and
    # no one spelling is safe in both. The arguments are shown as data instead of as a line.
    return (
        "(not shown as one line: an argument holds characters a Windows shell would act on)\n"
        "  arguments: " + json.dumps(words)
    )


def cmd_repro(args: argparse.Namespace) -> int:
    from .cli import _resolve, _table

    reader = _resolve(args.run)
    result = lineage.reproduce(reader)
    if args.json:
        print(json.dumps(result, default=str))
        return 0 if result["reproducible"] else 1

    def brief(value: Any) -> str:
        text = "-" if value is None else str(value)
        return text if len(text) <= 16 else text[:12] + "…"

    rows = [[c["name"], c["status"], brief(c["recorded"]), brief(c["current"])]
            for c in result["checks"]]  # fmt: skip
    print(_table(["check", "status", "recorded", "now"], rows))
    for check in result["checks"]:
        if check.get("note"):
            print(f"  {check['name']}: {check['note']}")
    print(f"\nseed: {result['seed'] if result['seed'] is not None else 'not recorded'}")
    print("to run it again:")
    print("  " + _for_pasting(result["command"]))
    if result.get("command_note"):
        print(result["command_note"])
    differing = [c["name"] for c in result["checks"] if c["status"] == "differs"]
    unknown = [c["name"] for c in result["checks"] if c["status"] == "unknown"]
    if differing:
        print(f"\nwould differ from the original: {', '.join(differing)}")
    if unknown:
        print(f"could not be checked: {', '.join(unknown)}")
    if not differing and not unknown:
        print("\neverything that can be checked matches the original run")
    return 0 if not differing else 1


def cmd_analyze(args: argparse.Namespace) -> int:
    """Run analyses against a finished run, in the environment that run trained in.

    An imported run never chooses the environment; see below.
    """
    from .cli import _resolve, _tilde, _validate_backend_names
    from .supervisor import _sdk_path

    if args.backend:
        _validate_backend_names([args.backend.strip()], "tt analyze")
    reader = _resolve(args.run)
    # FILE.py or FILE.py:FUNCTION. A Windows path has a colon of its own after
    # the drive letter, so only a trailing `:identifier` counts as a function.
    given = args.spec or "analysis_spec.py"
    head, colon, tail = given.rpartition(":")
    function = tail if colon and tail.isidentifier() and len(head) > 1 else None
    spec_path = Path(head if function else given)
    tried = [spec_path.resolve()]
    if not spec_path.is_file() and not reader.is_imported():
        cwd = reader.launch().get("cwd")
        if isinstance(cwd, str) and cwd and not spec_path.is_absolute():
            tried.append(Path(cwd) / spec_path)
            if tried[-1].is_file():
                spec_path = tried[-1]
    if not spec_path.is_file():
        raise SystemExit(
            "tt analyze: no spec file at "
            + " or ".join(map(str, tried))
            + (
                ""
                if args.spec
                else ". Name one with --spec; docs/analysis-spec.md says how to write it"
            )  # fmt: skip
        )
    if not require_yes(
        args,
        "tt analyze",
        f"execute analysis spec {_tilde(str(spec_path.resolve()))} on run {reader.id}",
    ):
        return AGENT_REFUSAL_CODE
    print(f"[tt] using spec {_tilde(str(spec_path.resolve()))}", file=sys.stderr, flush=True)
    # What an imported run recorded was written by someone else. Its environment
    # names an interpreter to start, so it is never used: the analysis runs in
    # `--env`, in this machine's own environment for `--backend`, or in the
    # current one. The same goes for the backend name it recorded.
    imported = reader.is_imported()
    launch_info = reader.launch()
    # A run recorded without machine details kept only the kind and name of
    # its environment, which is not enough to start it.
    usable = not imported and launch_info.get("relaunchable") is not False
    recorded = launch_info.get("environment") if usable else None
    backend = args.backend
    if not backend and not imported:
        # A hand-edited provenance.json can hold anything here; only a name is a backend.
        backend = provenance_section(reader.provenance(), "backend").get("backend")
        backend = backend if isinstance(backend, str) else None
    if args.env:
        spec = envspec.from_flag(args.env)
    else:
        spec = envspec.for_backend(backend) if args.backend else None
        if spec is None:
            try:
                spec = envspec.EnvSpec(**recorded) if recorded else envspec.EnvSpec("current")
            except TypeError:  # a record of an unexpected shape
                spec = envspec.EnvSpec("current")
    if imported:
        print(f"[tt] {reader.id} is an imported run: the environment it recorded is not used",
              file=sys.stderr, flush=True)  # fmt: skip
    command = [
        envspec.default_python(), "-m", "training_tracker.analysis.runner",
        "--run-dir", str(reader.paths.root),
        "--spec", str(spec_path.resolve()) + (f":{function}" if function else ""),
        "--checkpoint", args.checkpoint,
    ]  # fmt: skip
    if args.what:
        command += ["--what", args.what]
    for option in args.option or []:
        command += ["--option", option]
    if args.check:
        command += ["--check"] + (["--json"] if args.json else [])
    env = dict(os.environ)
    env["TT_HOME"] = str(tt_home().resolve())
    if agent_mode():
        env["TT_STRICT_DEVICE"] = "1"
    if backend:
        env["TT_BACKEND"] = backend
    env["PYTHONUNBUFFERED"] = "1"
    try:
        argv, env = envspec.build(spec, command, env)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"tt analyze: {exc}") from None
    env["PYTHONPATH"] = os.pathsep.join(p for p in (_sdk_path(), env.get("PYTHONPATH", "")) if p)
    # Imported here: `envs` reads the launcher.
    from ..envs.tools import child_path, resolve_command

    # `PATH` only: `shutil.which` looks in the working directory first on Windows.
    try:
        argv[0] = resolve_command(argv[0], child_path(env))
    except FileNotFoundError:
        raise SystemExit(f"tt analyze: could not start {argv[0]}: not found on PATH") from None
    before = {entry["name"] for entry in list_results(reader.paths.root)}
    print(f"[tt] {'checking the spec for' if args.check else 'analysing'} {reader.id} in "
          f"{_tilde(spec.label())}" + (f" backend={backend}" if backend else ""),
          file=sys.stderr, flush=True)  # fmt: skip
    code = subprocess.run(argv, env=env, cwd=spec_path.resolve().parent).returncode
    if args.check:
        return code
    added = [e for e in list_results(reader.paths.root) if e["name"] not in before]
    print(f"[tt] {len(added)} result(s) recorded", file=sys.stderr)
    for entry in added:
        print(f"  {entry['kind']:<18} {entry['name']}")
    return code


def _analysis_text(record: dict[str, Any]) -> str:
    """One analysis in words: its summary sentence, its numbers and its tables."""
    from .cli import _fmt_number, _table

    # A result imported in a bundle was written by someone else: what is not of the shape a
    # result has is left out, and the rest is printed.
    def listed(value: Any) -> list[Any]:
        return value if isinstance(value, list) else []

    def table(columns: Any, rows: Any) -> str:
        # A row of another length than the columns is padded with `-` or cut to fit them.
        columns = [str(column) for column in listed(columns)]
        width = len(columns)
        cells = [
            [_fmt_number(cell) for cell in (row + [None] * width)[:width]]
            for row in listed(rows)
            if isinstance(row, list)
        ]
        return "  " + _table(columns, cells).replace("\n", "\n  ")

    data = record.get("data")
    data = data if isinstance(data, dict) else {}
    lines = [f"{record.get('name')}  ({record.get('title')}, step {record.get('step')})"]
    for key, value in data.items():
        if key == "blocks":
            continue
        if isinstance(value, (bool, int, float, str)):
            lines.append(f"  {value}" if key == "summary" else f"  {key} = {_fmt_number(value)}")
        elif isinstance(value, list) and value and all(isinstance(row, dict) for row in value):
            columns = [k for k, v in value[0].items() if not isinstance(v, (list, dict))]
            lines.append(table(columns, [[row.get(c) for c in columns] for row in value]))
    for block in listed(data.get("blocks")):
        if not isinstance(block, dict):
            continue
        if block.get("type") == "tiles":
            lines += [
                f"  {item.get('label')} = {_fmt_number(item.get('value'))}"
                for item in listed(block.get("items"))
                if isinstance(item, dict)
            ]
        elif block.get("type") == "table":
            lines.append(table(block.get("columns"), block.get("rows")))
    return "\n".join(lines)


def cmd_analyses(args: argparse.Namespace) -> int:
    from .cli import _fmt_time, _resolve, _table

    reader = _resolve(args.run)
    results = list_results(reader.paths.root)
    if args.names:

        def wanted(result: dict[str, Any], name: str) -> bool:
            # `tt analyze --what` spells with underscores what a result's name has hyphens for,
            # and an attribution result is named after its method: `attr-gradient-shap`.
            start = name.replace("_", "-")
            return result["name"].startswith((start, f"attr-{start}")) or result["kind"] == name

        missing = [n for n in args.names if not any(wanted(r, n) for r in results)]
        if missing:
            raise SystemExit(
                f"tt analyses: {reader.id} has no analysis named {', '.join(missing)}; "
                f"`tt analyses {reader.id}` lists them"
            )
        chosen = [r["name"] for r in results if any(wanted(r, n) for n in args.names)]
        records = [r for r in (load_result(reader.paths.root, name) for name in chosen) if r]
        if args.json:
            print(json.dumps(json_safe(records)))
        else:
            print("\n\n".join(_analysis_text(record) for record in records))
        return 0
    if args.json:
        print(json.dumps(results))
        return 0
    if not results:
        print(f"{reader.id}: no analysis results. Create some with `tt analyze`.")
        return 0
    rows = [[r["kind"], r["name"], r.get("step") if r.get("step") is not None else "-",
             _fmt_time(r.get("created"))] for r in results]  # fmt: skip
    print(_table(["KIND", "NAME", "STEP", "CREATED"], rows))
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser(
        "trace",
        help="show what a run, model or file was built from and led to",
        epilog="examples:\n  tt trace latest\n  tt trace model:mnist-vae:v3",
    )
    p.add_argument("ref", help="run id or name, model:NAME[:vN], a file path, or a SHA-256 hash")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_trace)

    p = sub.add_parser(
        "verify",
        help="check a run's files against their recorded hashes",
        epilog="example:\n  tt verify latest",
    )
    p.add_argument("run", nargs="?", default="latest")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser(
        "repro",
        help="show what would differ if a run were repeated now",
        epilog="example:\n  tt repro latest",
    )
    p.add_argument("run", nargs="?", default="latest")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_repro)

    p = sub.add_parser(
        "analyze",
        help="run analyses on a run: loss landscape, attribution, representations, units, patching",
        epilog=(
            "examples:\n"
            "  tt analyze latest --check\n"
            "  tt analyze latest --what sharpness,landscape_2d --checkpoint best"
        ),
    )
    p.add_argument("run")
    p.add_argument(
        "--spec",
        help="FILE.py[:FUNCTION] that builds the context; default analysis_spec.py, looked "
        "for here and where the run was started",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="build the spec and say which analyses it provides for; analyse nothing",
    )
    p.add_argument("--json", action="store_true", help="with --check, print the answer as JSON")
    p.add_argument("--what", help="comma-separated analyses; default is every one that applies")
    p.add_argument("--checkpoint", default="latest", help="latest, best, a step, or a file name")
    p.add_argument("--backend", help="analyse on a different backend than the run trained on")
    p.add_argument("-e", "--env", help="environment to run in, overriding the recorded one")
    p.add_argument(
        "--option",
        action="append",
        help=(
            "KEY=VALUE shared by analyses, or ANALYSIS.KEY=VALUE for one analysis; "
            "checkpoint_metric and checkpoint_mode select the best checkpoint"
        ),
    )
    p.add_argument(
        "--yes",
        action="store_true",
        help="confirm executing the spec file in agent mode",
    )
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser(
        "analyses",
        help="results of model analyses, if any were run",
        epilog="examples:\n  tt analyses latest\n  tt analyses latest ablation dead_units",
    )
    p.add_argument("run", nargs="?", default="latest")
    p.add_argument(
        "names",
        nargs="*",
        metavar="NAME",
        help="results to print in full: a name, the start of one, a kind, or a name as "
        "`tt analyze --what` takes it (`ablation`, `dead_units`). With none, the list",
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_analyses)
