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
import sys
from datetime import datetime
from typing import Any

from .. import envs
from .._util import warn
from ..envs import presets, registry
from ..envs.model import Request, Step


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


def create(data: dict[str, Any], dry_run: bool, command: str) -> int:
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
    return create(data, args.dry_run, "tt env create")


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


def cmd_remove(args: argparse.Namespace) -> int:
    from .cli import _tilde

    recorded = registry.read()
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
    )
    actions = parser.add_subparsers(dest="action", required=True)

    p = actions.add_parser("tools", help="which tools are installed, and the PyTorch builds")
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

    p = actions.add_parser("list", help="the environments the settings know")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_list)

    p = actions.add_parser(
        "check", help="start an environment's interpreter and report Python, torch and backend"
    )
    p.add_argument("name", metavar="NAME", help="an environment, or a backend that has one")
    p.set_defaults(func=cmd_check)

    p = actions.add_parser(
        "remove",
        help="forget an environment; --delete also removes the directory the tracker created",
    )
    p.add_argument("name", metavar="NAME", help="an environment, or a backend that has one")
    p.add_argument(
        "--delete",
        action="store_true",
        help="also delete the directory, if the tracker created it and its marker is in it",
    )
    p.set_defaults(func=cmd_remove)
