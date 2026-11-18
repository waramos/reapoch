"""`tt project new`: a directory with tt.toml, train.py, .gitignore and AGENTS.md.

    tt project new DIR                        the project files
    tt project new DIR --tool uv --torch cpu  and an environment inside the directory

With `--tool` the environment is created exactly as `tt env create` would, in
the project's default place, and takes the same options.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any

from .. import envs
from .._util import warn
from . import env_cli
from .guard import AGENT_REFUSAL_CODE, require_yes

# The options that describe an environment and so mean nothing without --tool.
_NEED_TOOL = {
    "python": "--python",
    "torch": "--torch",
    "gpu_target": "--gpu-target",
    "packages": "--with",
    "index_url": "--index-url",
    "register_as": "--register-as",
    "target": "--global and --local",
    "env_name": "--env-name",
}


def _project_only(args: argparse.Namespace) -> int:
    """Write the project's files, without an environment."""
    from .cli import _tilde

    given = [flag for name, flag in _NEED_TOOL.items() if getattr(args, name)]
    if given:
        raise SystemExit(
            f"tt project new: {', '.join(given)} describe an environment; give --tool as well"
        )
    machine = envs.this_machine()
    project, problems, warnings = envs.validate_project(
        args.directory, args.name, args.git, machine, agents_md=not args.no_agents_md
    )
    if project is None:
        env_cli.refuse("tt project new", problems)
    for warning in warnings:
        warn(_tilde(warning))
    if (
        args.git
        and not args.dry_run
        and not require_yes(
            args,
            "tt project new --git",
            f"create project {project.name} and run git init in {_tilde(project.directory)}",
        )
    ):
        return AGENT_REFUSAL_CODE
    steps = envs.project_steps(project, machine.platform)
    result = env_cli.carry_out(steps, machine.platform, args.dry_run)
    if result is None:
        return 0
    if not result.ok:
        raise SystemExit(_tilde(f"tt project new: {result.error}"))
    print(_tilde(f"Created project {project.name} in {project.directory}"))
    print("  try it     tt run -- python train.py     (in that directory)")
    print("  add an environment later with `tt env create NAME --tool TOOL` in that directory")
    return 0


def cmd_new(args: argparse.Namespace) -> int:
    if args.tool is None:
        return _project_only(args)
    # Without a name the project is called after its directory, and the
    # environment after the project.
    name = args.name or Path(os.path.abspath(os.path.expanduser(args.directory))).name
    data = env_cli.request_fields(args)
    data.update(
        name=args.env_name or re.sub(r"[^A-Za-z0-9._-]", "-", name),
        path=args.directory,
        project={"name": name, "git": args.git, "agents_md": not args.no_agents_md},
    )
    return env_cli.create(data, args.dry_run, "tt project new", yes=args.yes)


def register(sub: Any) -> None:
    parser = sub.add_parser(
        "project",
        help="start a new project directory",
        epilog=(
            "examples:\n  tt project new my-proj\n  tt project new my-proj --tool uv --torch cpu"
        ),
    )
    actions = parser.add_subparsers(dest="action", required=True)
    p = actions.add_parser(
        "new",
        help="create project files, optionally an environment",
        description=(
            "Create a project: the directory if it is not there, a tt.toml with the "
            "project's name, a small instrumented train.py that runs without PyTorch, and a "
            ".gitignore that lists tt.local.toml and the environment directories. A file that "
            "is already there is never replaced. An AGENTS.md training contract is included "
            "unless --no-agents-md is given. With --tool an environment is created "
            "inside the directory as `tt env create` would."
        ),
        epilog=(
            "examples:\n  tt project new my-proj\n  tt project new my-proj --name my-proj --git"
        ),
    )
    p.add_argument("directory", metavar="DIR", help="the project directory")
    p.add_argument("--name", help="the project's name; default: the directory's name")
    p.add_argument(
        "--no-agents-md", action="store_true", help="omit the project AGENTS.md template"
    )
    p.add_argument("--git", action="store_true", help="also start a git repository there")
    p.add_argument(
        "--env-name",
        metavar="NAME",
        help="with --tool: what the tracker calls the environment; default: the project's name",
    )
    env_cli.add_environment_arguments(p, tool_required=False)
    p.set_defaults(func=cmd_new)
