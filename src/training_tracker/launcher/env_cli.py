"""`tt env`: create the environment a training command runs in, and look after it.

    tt env tools                      which tools are installed, which PyTorch builds apply
    tt env create NAME --tool uv      create one; --dry-run prints the commands instead
    tt env list                       the environments the settings know
    tt env check NAME                 start its interpreter and say what it has
    tt env remove NAME [--delete]     forget it; --delete also removes what was created

The work is done by `training_tracker.envs`, which the dashboard uses as well.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from .. import envs, settings
from .._util import warn
from ..envs import presets, registry
from ..envs.model import Request, Step
from .guard import AGENT_REFUSAL_CODE, require_yes


def refuse(command: str, problems: list[str]) -> None:
    """End the command with every problem of a request, one per line."""
    from .cli import _tilde

    if len(problems) == 1:
        raise SystemExit(_tilde(f"{command}: {problems[0]}"))
    lines = [f"{command}: {len(problems)} things need to change"]
    lines += [f"  - {problem}" for problem in problems]
    raise SystemExit(_tilde("\n".join(lines)))


def add_environment_arguments(parser: argparse.ArgumentParser, tool_required: bool) -> None:
    """The options that describe an environment, shared by `tt env create` and `tt project new`."""
    parser.add_argument(
        "--tool", choices=envs.TOOLS, required=tool_required, help="what creates the environment"
    )
    parser.add_argument(
        "--python",
        metavar="VERSION",
        help="the Python version, such as 3.12. Default: 3.12; for venv the Python tt runs on; "
        "for pixi with a pixi.toml that is already there, the one that manifest asks for",
    )
    parser.add_argument(
        "--torch",
        choices=presets.NAMES,
        help="a PyTorch build to install; `tt env tools` lists them. Default: none",
    )
    parser.add_argument(
        "--gpu-target",
        metavar="gfxNNNN",
        help="GPU target for AMD's own ROCm build (--torch rocm). On Windows, omitted: "
        "recognise the machine's GPU name. On Linux, omitted: PyTorch's own build",
    )
    parser.add_argument(
        "--with",
        dest="packages",
        action="extend",
        nargs="+",
        metavar="PACKAGE",
        help="extra packages by name, such as numpy or numpy>=2",
    )
    parser.add_argument(
        "--set",
        dest="sets",
        action="append",
        choices=sorted(presets.PACKAGE_SETS),
        help="a named set of extra packages, installed like --with; `tt env tools` lists "
        "what is in each. Repeatable",
    )
    parser.add_argument(
        "--index-url",
        metavar="URL",
        help="a package index to take the PyTorch build from in place of the preset's own; "
        "without --torch, the index for the --with packages",
    )
    parser.add_argument(
        "--register-as",
        metavar="BACKEND",
        help="use the environment for this backend: writes backends.environments.BACKEND, "
        "to tt.local.toml inside a project (of a new project: its own) and to the global "
        "settings file otherwise",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--global",
        dest="target",
        action="store_const",
        const="global",
        help="with --register-as: write to the global settings file",
    )
    group.add_argument(
        "--local",
        dest="target",
        action="store_const",
        const="local",
        help="with --register-as: write to the project's tt.local.toml",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the commands that would run, one per line, and run nothing",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="confirm running environment tools and changing configuration in agent mode",
    )


def request_fields(args: argparse.Namespace) -> dict[str, Any]:
    """The fields of a request that `add_environment_arguments` collects."""
    return {
        "tool": args.tool,
        "python": args.python,
        "torch": args.torch,
        "gpu_target": args.gpu_target,
        "packages": presets.packages_of(args.sets or [], args.packages or []),
        "index_url": args.index_url,
        "register_as": args.register_as,
        "target": args.target,
    }


def _print_line(line: str) -> None:
    print(line, flush=True)


def carry_out(steps: list[Step], platform: str, dry_run: bool) -> envs.PlanResult | None:
    """Print a plan with `dry_run` and return None; otherwise run it, printing what happens."""
    if dry_run:
        for step in steps:
            print(envs.describe(step, platform))
        return None
    return envs.run_plan(steps, _print_line)


def _use_flag(entry: dict[str, str]) -> str:
    """The `-e` value of `tt run` that names an environment's settings entry."""
    if "venv" in entry:
        return f"venv:{entry['venv']}"
    if "python" in entry:
        return f"python:{entry['python']}"
    return f"pixi:{entry['pixi']}@{entry['manifest']}"


def _summary(request: Request) -> str:
    entry = registry.entry_for(request.tool, request.location, request.platform)
    lines = [f"Created environment {request.name} with {request.tool} in {request.location}"]
    lines.append(f"  check it   tt env check {request.name}")
    if request.register is not None:
        how = ["--backend", request.register.backend]
    else:
        how = ["-e", _use_flag(entry)]
    # Quoted like a dry run's commands: a path with a space in it is one argument.
    use = envs.command_text(["tt", "run", *how, "--", "python", "train.py"], request.platform)
    # The script of a new project, and a setting in its local file, are in that project.
    where = "     (in that directory)" if request.project is not None else ""
    lines.append(f"  use it     {use}{where}")
    return "\n".join(lines)


def create(data: dict[str, Any], dry_run: bool, command: str, *, yes: bool = False) -> int:
    """Validate a request, then print or run its plan. Shared with `tt project new`."""
    from .cli import _tilde

    machine = envs.this_machine()
    if (
        machine.platform in ("win32", "linux")
        and data.get("torch") == "rocm"
        and data.get("gpu_target") is None
    ):
        # CLI discovery is allowed to probe. Dashboard validation keeps its
        # cached, read-only callback and never starts a hardware query.
        from dataclasses import replace

        from ..probes.hardware import system_info

        gpu = system_info().get("gpu")
        machine = replace(machine, find_gpu=lambda: gpu)
    request, problems = envs.validate_request(data, machine)
    if request is None:
        refuse(command, problems)
    for warning in request.warnings:
        warn(_tilde(warning))
    if not dry_run and not require_yes(
        argparse.Namespace(yes=yes),
        command,
        f"create environment {request.name} with {request.tool} in {_tilde(request.location)}",
    ):
        return AGENT_REFUSAL_CODE
    try:
        result = carry_out(envs.plan(request, machine.tools), request.platform, dry_run)
    except KeyboardInterrupt:
        print(f"\n{command}: interrupted.{_leftover(request)}", file=sys.stderr)
        raise
    if result is None:
        return 0
    if not result.ok:
        raise SystemExit(_tilde(f"{command}: {result.error}{_leftover(request)}"))
    print(_tilde(_summary(request)))
    return 0


def _leftover(request: Request) -> str:
    """What to say about a half-made environment when creating it did not finish.

    The registry entry is written early, so that what was created can be
    removed with the tracker's own command instead of by hand.
    """
    if request.name not in registry.read():
        return ""
    return (
        f"\nWhat was created is recorded as {request.name}: "
        f"`tt env remove {request.name} --delete` removes it."
    )


# --- the commands ----------------------------------------------------------------------


def cmd_tools(args: argparse.Namespace) -> int:
    from .cli import _table, _tilde, _without_home

    machine = envs.this_machine()
    described = envs.describe_tools(machine)
    if args.json:
        print(json.dumps(_without_home(described), indent=2))
        return 0
    rows = []
    for name in envs.TOOLS:
        tool = machine.tools[name]
        missing = getattr(tool, "reason", None) or f"not installed (see {tool.site})"
        found = _tilde(tool.path) if tool.available else missing
        rows.append([name, tool.version or "-", found])
    print(_table(["TOOL", "VERSION", "FOUND"], rows))
    print()
    print(f"PyTorch builds on this platform ({machine.platform}):")
    for preset in envs.presets_for(machine.platform):
        state = "available" if preset["available"] else f"unavailable: {preset['reason']}"
        packages = " ".join(preset["packages"]) or "-"
        print(f"  {preset['name']:<9} {state:<28} {packages}")
        if preset["note"]:
            print(f"            {preset['note']}")
    print()
    print("Sets of extra packages (--set):")
    for name, about in described["package_sets"].items():
        print(f"  {name:<9} {' '.join(about['packages'])}")
        print(f"            {about['note']}")
    return 0


def cmd_create(args: argparse.Namespace) -> int:
    data = request_fields(args)
    data.update(name=args.name, path=args.path, in_store=args.in_store)
    return create(data, args.dry_run, "tt env create", yes=args.yes)


def _when(created: float | None) -> str:
    return datetime.fromtimestamp(created).strftime("%Y-%m-%d") if created else "-"


def cmd_list(args: argparse.Namespace) -> int:
    from .cli import _table, _tilde, _without_home

    rows = envs.list_environments()
    if args.json:
        print(json.dumps(_without_home({"envs": rows}), indent=2))
        return 0
    if not rows:
        print("no environments yet: create one with `tt env create NAME --tool TOOL`")
        return 0
    table = [
        [
            row["name"],
            row["tool"] or "by hand",
            row["kind"] or "-",
            row["python"] or "-",
            row["torch"] or "-",
            ",".join(row["backends"]) or "-",
            "yes" if row["exists"] else "no",
            _when(row["created"]),
            _tilde(row["location"]),
        ]
        for row in rows
    ]
    headers = ["NAME", "TOOL", "KIND", "PYTHON", "TORCH", "BACKENDS", "EXISTS", "CREATED", "WHERE"]
    print(_table(headers, table))
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    from .cli import _tilde

    try:
        report = envs.check(args.name)
    except LookupError as exc:
        raise SystemExit(f"tt env check: {exc}") from None
    print(f"{report['name']}: {'ok' if report['ok'] else 'not usable'}")
    print(f"  python     {report['python'] or '-'}")
    print(f"  torch      {report['torch'] or 'not installed'}")
    if report["backend"]:
        print(f"  backend    {report['backend']} ({report['device']})")
    importable = "can be imported" if report["tracker_importable"] else "cannot be imported"
    print(f"  tracker    {importable}")
    if report["error"]:
        print(_tilde(f"  problem    {report['error']}"))
    return 0 if report["ok"] else 1


# How each tool empties the cache it installs from. An environment's files are often links
# into that cache, so deleting the environment alone can free nothing: on the machine this
# was found on, a deleted 5.5 GB environment came off the disk only with `uv cache clean`.
_CACHE_CLEANERS = {
    "uv": "uv cache clean",
    "venv": "pip cache purge",
    "pixi": "pixi clean cache",
    "conda": "conda clean --all",
    "mamba": "mamba clean --all",
}


_BYTES_UNITS = ("B", "KB", "MB", "GB", "TB")


def _format_bytes(count: int) -> str:
    if count < 1024:
        return f"{count} bytes"
    value = float(count)
    for unit in _BYTES_UNITS:
        if value < 1024 or unit == _BYTES_UNITS[-1]:
            return f"{value:.1f} {unit} ({count} bytes)"
        value /= 1024
    return f"{count} bytes"


def _planned_unset(entry: Any, effective: settings.Settings) -> list[str]:
    target = registry._spec(entry, Path.cwd())
    done = []
    for layer in effective.layers:
        values = effective.by_layer.get(layer.name, {})
        entries = values.get("backends", {}).get("environments", {})
        for backend, value in entries.items():
            if registry._same(target, registry._spec(value, layer.path.parent)):
                done.append(f"backends.environments.{backend} ({layer.name})")
    return done


def _planned_delete(
    name: str, found: envs.Found, recorded: dict[str, dict[str, Any]]
) -> tuple[list[tuple[str, int]], list[str], bool]:
    """Return `([(path, bytes), ...], left_notes, missing)` without modifying disk."""
    from ..store import gc

    if not found.managed or found.record is None:
        raise envs.Refused(
            f"{name} was set up by hand, not created by the tracker, so its directory is "
            "never deleted. Without --delete it is taken out of the settings only"
        )
    record = recorded.get(found.name)
    if record is None:
        raise envs.Refused(f"no environment named {found.name} is recorded, so nothing is deleted")
    directory = Path(record["path"])
    if registry._lstat(directory) is None:
        return [], [], True
    if not registry.is_real_directory(directory):
        raise envs.Refused(
            f"{directory} is a link or a junction, not a directory; it is not deleted"
        )
    if not registry._same_path(os.path.realpath(directory), str(directory)):
        raise envs.Refused(f"{directory} is now reached through a link or a junction; not deleted")
    marker = registry.read_marker(directory)
    if marker is None:
        raise envs.Refused(
            f"{directory} has no {envs.MARKER_FILE} written by the tracker, so nothing shows that "
            "the tracker created it; it is not deleted"
        )
    if marker.get("name") != found.name or marker.get("tool") != record["tool"]:
        raise envs.Refused(
            f"the {envs.MARKER_FILE} in {directory} names another environment or tool; not deleted"
        )
    if record["tool"] != "pixi":
        return [(str(directory), gc.tree_size(directory))], [], False

    deleted: list[tuple[str, int]] = []
    left: list[str] = []
    environment = directory / ".pixi"
    if registry.is_real_directory(environment):
        deleted.append((str(environment), gc.tree_size(environment)))
    elif registry._lstat(environment) is not None:
        left.append(f"{environment}: it is a link, not a directory")
    created = marker.get("created_files")
    created = created if isinstance(created, list) else []
    others = sorted(entry for entry in os.listdir(directory) if entry not in registry._PIXI_OWN)
    for manifest in registry._PIXI_MANIFESTS:
        path = directory / manifest
        info = registry._lstat(path)
        if info is None:
            continue
        if manifest not in created:
            left.append(f"{path}: it was there before the environment was created")
        elif others:
            left.append(f"{path}: the directory also holds {', '.join(others[:5])}")
        elif registry._is_plain_file(path):
            deleted.append((str(path), info.st_size))
        else:
            left.append(f"{path}: it is not a plain file")
    marker_path = directory / envs.MARKER_FILE
    marker_info = registry._lstat(marker_path)
    deleted.append((str(marker_path), marker_info.st_size if marker_info is not None else 0))
    return deleted, left, False


def _dry_run_remove(args: argparse.Namespace, recorded: dict[str, dict[str, Any]]) -> int:
    from .cli import _tilde

    effective = settings.load(refresh=True, quiet=True)
    found = envs.find(args.name, effective)
    if found is None:
        raise SystemExit(f"tt env remove: no environment or backend is called {args.name}")
    deleted: list[tuple[str, int]] = []
    left: list[str] = []
    missing = False
    if args.delete:
        try:
            deleted, left, missing = _planned_delete(args.name, found, recorded)
        except ValueError as exc:
            raise SystemExit(_tilde(f"tt env remove: {exc}")) from None
    forgotten = found.managed and registry.unusable() is None and found.name in recorded
    unset = _planned_unset(found.entry, effective)

    if found.name != args.name:
        print(f"{args.name} is the environment {found.name}.")
    if forgotten:
        print(f"Would forget the environment {found.name}.")
    for key in unset:
        print(f"Would remove the setting {key}.")
    for path, _ in deleted:
        print(_tilde(f"Would delete {path}"))
    if args.delete and not missing:
        freed = sum(size for _, size in deleted)
        print(f"Would free {_format_bytes(freed)}.")
        cleaner = _CACHE_CLEANERS.get((recorded.get(found.name) or {}).get("tool"))
        if deleted and cleaner:
            print(
                "Its packages may still take space in the cache they were installed from; "
                f"`{cleaner}` empties that cache."
            )
    for note in left:
        print(_tilde(f"Would leave {note}"))
    if missing:
        print("Its directory was gone already.")
    if not (forgotten or unset or deleted):
        print("Nothing would change.")
    return 0


def cmd_remove(args: argparse.Namespace) -> int:
    from .cli import _tilde

    recorded = registry.read()
    if args.dry_run:
        return _dry_run_remove(args, recorded)
    would_do = f"forget environment {args.name}" + (
        " and delete its directory" if args.delete else ""
    )
    if not require_yes(args, "tt env remove", would_do):
        return AGENT_REFUSAL_CODE
    try:
        removal = envs.remove(args.name, delete=args.delete)
    except (LookupError, ValueError) as exc:
        # Unknown name, a directory that may not be deleted, or a settings file
        # that cannot be edited safely.
        raise SystemExit(_tilde(f"tt env remove: {exc}")) from None
    except OSError as exc:
        # Deleting stopped half way. Nothing was forgotten, so it can be run again.
        where = f": {exc.filename}" if exc.filename else ""
        raise SystemExit(
            _tilde(
                f"tt env remove: could not delete everything ({exc.strerror or exc}{where}). "
                "The environment is still recorded; close what uses it and run the command "
                "again."
            )
        ) from None
    if removal.name != args.name:
        print(f"{args.name} is the environment {removal.name}.")
    if removal.forgotten:
        print(f"Forgot the environment {removal.name}.")
    for key in removal.unset:
        print(f"Removed the setting {key}.")
    for path in removal.deleted:
        print(_tilde(f"Deleted {path}"))
    cleaner = _CACHE_CLEANERS.get((recorded.get(removal.name) or {}).get("tool"))
    if removal.deleted and cleaner:
        print(
            "Its packages may still take space in the cache they were installed from; "
            f"`{cleaner}` empties that cache."
        )
    for note in removal.left:
        print(_tilde(f"Left {note}"))
    if removal.missing:
        print("Its directory was gone already.")
    if not (removal.forgotten or removal.unset or removal.deleted):
        print("Nothing needed to change.")
    return 0


def register(sub: Any) -> None:
    parser = sub.add_parser(
        "env",
        help="create, list, check and remove the environments training runs in",
        description=(
            "Create an environment with uv, pixi, venv, conda or mamba, optionally with a "
            "PyTorch build, and use it for a backend. The tracker's own package is not "
            "installed into it: the launcher makes it importable. docs/environments.md has "
            "the details."
        ),
        epilog=("examples:\n  tt env tools\n  tt env create train-cpu --tool uv --torch cpu"),
    )
    actions = parser.add_subparsers(dest="action", required=True)

    p = actions.add_parser(
        "tools",
        help="which tools are installed, and the PyTorch builds",
        epilog="example:\n  tt env tools",
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_tools)

    p = actions.add_parser(
        "create",
        help="create an environment",
        description=(
            "Create an environment. Without --path it goes into the project you are in "
            "(.venv for uv and venv, the project directory itself for pixi, .conda for conda "
            "and mamba), and outside a project, or with --in-store, to envs/NAME in the store."
        ),
        epilog="example:\n  tt env create train-cpu --tool uv --torch cpu --dry-run",
    )
    p.add_argument("name", metavar="NAME", help="what the tracker calls the environment")
    where = p.add_mutually_exclusive_group()
    where.add_argument(
        "--path", metavar="DIR", help="where it goes; for pixi, where pixi.toml goes"
    )
    where.add_argument(
        "--in-store",
        action="store_true",
        help="put it into the store, at envs/NAME, also when you are inside a project",
    )
    add_environment_arguments(p, tool_required=True)
    p.set_defaults(func=cmd_create)

    p = actions.add_parser(
        "list",
        help="the environments the settings know",
        epilog="example:\n  tt env list",
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_list)

    p = actions.add_parser(
        "check",
        help="start an environment's interpreter and report Python, torch and backend",
        epilog="example:\n  tt env check train-cpu",
    )
    p.add_argument("name", metavar="NAME", help="an environment, or a backend that has one")
    p.set_defaults(func=cmd_check)

    p = actions.add_parser(
        "remove",
        help="forget an environment; --delete also removes the directory the tracker created",
        epilog=(
            "examples:\n  tt env remove train-cpu --dry-run\n  tt env remove train-cpu --delete"
        ),
    )
    p.add_argument("name", metavar="NAME", help="an environment, or a backend that has one")
    p.add_argument(
        "--delete",
        action="store_true",
        help="also delete the directory, if the tracker created it and its marker is in it",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print what would be forgotten or deleted, and change nothing",
    )
    p.add_argument("--yes", action="store_true", help="confirm removal in agent mode")
    p.set_defaults(func=cmd_remove)
