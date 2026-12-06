"""Inspect and edit layered settings without starting a training process."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .. import settings
from .._util import private_mkdir, run_git
from ..sdk.config import flatten, parse_value
from . import envspec
from .guard import AGENT_REFUSAL_CODE, require_yes


def _root() -> Path:
    return settings.find_project_root() or Path.cwd()


def target_file(kind: str | None, key: str = "") -> tuple[str, Path]:
    """The layer and file a setting is written to.

    `kind` is `global`, `project` or `local`, or None to choose by the setting:
    inside a project a machine setting goes to the local file and any other to
    `tt.toml`; outside a project everything goes to the global file.
    """
    root = settings.find_project_root()
    if kind is None:
        kind = ("local" if settings.is_machine_key(key) else "project") if root else "global"
    if kind == "global":
        return kind, settings.global_config_path()
    if kind == "local":
        # The local file in effect, which may sit above this project in the repository.
        return kind, settings.find_local_file() or (root or Path.cwd()) / settings.LOCAL_FILE
    return kind, (root or Path.cwd()) / settings.PROJECT_FILE


def _target(args: argparse.Namespace, key: str = "") -> tuple[str, Path]:
    return target_file(args.target, key)


def approval_needed(kind: str, path: Path, key: str) -> bool:
    """True if writing this setting to this file must also approve the project directory.

    Raises ValueError, before anything is written, when the setting may not be
    written there at all.
    """
    machine = settings.is_machine_key(key)
    if kind == "project" and machine:
        raise ValueError("machine settings belong in --local or --global, never tt.toml")
    if kind == "local" and machine and settings._git_tracks(path):
        raise ValueError("tt.local.toml is tracked; untrack it before writing machine settings")
    if kind == "local" and machine and settings.git_unchecked(path):
        raise ValueError(
            "tt.local.toml is inside a git repository and git could not be asked whether the "
            "file is committed; install git or repair the repository, or use --global"
        )
    # Writing the first machine setting creates the local file, and a file this
    # command created is one the user wrote. A local file that was already here
    # may have arrived with the project: approving it is a decision of its own,
    # never a side effect.
    if kind == "local" and machine and not settings.is_trusted(path.parent):
        if path.exists():
            raise ValueError(
                f"{settings.LOCAL_FILE} already exists here and this project has "
                "not been approved on this machine. Read the file, then run "
                "'tt config trust'"
            )
        return True
    return False


def write_setting(kind: str, path: Path, key: str, value: Any) -> None:
    """Write one checked value by the rules of `tt config set`.

    `tt env create --register-as` writes a machine setting through this too, so
    that it can never do what `tt config set` would refuse.
    """
    approve = approval_needed(kind, path, key)
    settings.set_value(path, key, value)
    if approve:
        settings.trust_project(path.parent)


def _origin(effective: settings.Settings, key: str) -> str:
    """The layer a displayed value came from.

    An environment entry is recorded as one setting, `backends.environments.rocm`,
    but is displayed part by part, `backends.environments.rocm.venv`, so the
    layer is looked up under the key and then under each of its parents.
    """
    if key == "store":
        return effective.store_source()
    while key:
        if key in effective.sources:
            return effective.sources[key]
        key = key.rpartition(".")[0]
    return "default"


def _display(value: Any) -> str:
    from .cli import _tilde

    return _tilde(json.dumps(value, ensure_ascii=False))


def _ignore_local(root: Path) -> None:
    # Through whatever link the project was named: the repository is the real directory's.
    named, root = root, Path(os.path.realpath(root))
    if not any((p / ".git").exists() for p in {root, *root.parents, *named.parents}):
        return
    check = run_git(["check-ignore", "-q", settings.LOCAL_FILE], root, timeout=15)
    if check is None:
        raise ValueError("could not check whether tt.local.toml is gitignored")
    if check.returncode == 0:
        return
    path = root / ".gitignore"
    previous = path.read_text(encoding="utf-8") if path.exists() else ""
    with path.open("a", encoding="utf-8") as handle:
        if previous and not previous.endswith("\n"):
            handle.write("\n")
        handle.write("tt.local.toml\n")
    print("Added tt.local.toml to the project's .gitignore.")


def _value(key: str, text: str) -> Any:
    if key.startswith("backends.environments.") and text.startswith(("venv:", "python:", "pixi:")):
        if text.startswith(("venv:", "python:")):
            kind, value = text.split(":", 1)
            value = {kind: value}
        else:
            name, _, manifest = text[5:].partition("@")
            value = {"pixi": name}
            if manifest:
                value["manifest"] = manifest
    else:
        value = parse_value(text)
    clean, problem = settings.validate_value(key, value)
    if problem:
        raise ValueError(problem)
    return clean


def _validate(effective: settings.Settings) -> list[str]:
    problems = list(effective.warnings)
    if not effective.store().parent.is_dir():
        problems.append("store: parent directory does not exist")
    # Reuse the quiet snapshot: loading settings again would emit the same
    # warnings this command is about to print.
    for name, entry in effective.section("backends.environments").items():
        spec = envspec.from_config(entry, Path.cwd())
        if spec.kind == "venv":
            path = envspec.venv_python(spec.path)
        elif spec.kind == "python":
            path = Path(spec.path)
        else:
            path = Path(spec.manifest) if spec.manifest else _root() / "pixi.toml"
        if not path.is_file():
            problems.append(f"backends.environments.{name}: interpreter or manifest does not exist")
    for name, path in effective.section("datasets").items():
        if not Path(path).exists():
            problems.append(f"datasets.{name}: path does not exist")
    return problems


def cmd_config(args: argparse.Namespace) -> int:
    from .cli import _tilde, _without_home

    effective = settings.load(refresh=True, quiet=True)
    action = args.action
    try:
        if action == "show":
            values = {**effective.values, "store": str(effective.store())}
            sources = {**effective.sources, "store": effective.store_source()}
            if args.json:
                payload = (
                    values
                    if not args.origin
                    else {
                        "values": values,
                        "sources": sources,
                        "warnings": effective.warnings,
                    }
                )
                print(json.dumps(_without_home(payload), indent=2))
            else:
                for key, value in flatten(values).items():
                    origin = f" ({_origin(effective, key)})" if args.origin else ""
                    print(f"{key} = {_display(value)}{origin}")
            if not (args.json and args.origin):
                for problem in effective.warnings:
                    print(problem, file=sys.stderr if args.json else None)
        elif action == "path":
            for layer in effective.layers:
                details = f"exists={layer.exists}"
                if layer.name == "local":
                    details += f" tracked={layer.tracked} trusted={layer.trusted}"
                print(f"{layer.name}: {_tilde(layer.path)} ({details})")
            print(f"store: {_tilde(effective.store())} ({effective.store_source()})")
            print(f"config dir: {_tilde(settings.config_dir())}")
            root = effective.project_root
            print(f"project root: {_tilde(root) if root else 'none'}")
        elif action in ("trust", "untrust"):
            local = settings.find_local_file()
            root = local.parent if local is not None else _root()
            if action == "trust":
                if not require_yes(
                    args,
                    "tt config trust",
                    f"trust machine settings in {_tilde(root / settings.LOCAL_FILE)}",
                ):
                    return AGENT_REFUSAL_CODE
                if settings.trust_project(root):
                    print(
                        f"Approved this project directory. Its {settings.LOCAL_FILE}, as long as "
                        "git does not track it, may now choose where runs are stored, which "
                        "interpreters are run, where datasets are, how the store is cleaned up "
                        "and where the dashboard may create environments."
                    )
                else:
                    print("This project directory is already approved.")
            else:
                if not require_yes(
                    args,
                    "tt config untrust",
                    f"withdraw approval of machine settings for {_tilde(root)}",
                ):
                    return AGENT_REFUSAL_CODE
                if settings.untrust_project(root):
                    print("Withdrew approval of this project's machine settings.")
                else:
                    print("This project directory was not approved.")
        elif action == "get":
            missing = object()
            value = effective.get(args.key, missing)
            if value is missing:
                raise ValueError(f"unknown setting '{args.key}'")
            print(_display(value))
        elif action in ("set", "unset", "init"):
            key = getattr(args, "key", "")
            kind, path = _target(args, key)
            if action == "set":
                value = _value(key, args.value)
                approval_needed(kind, path, key)
                if settings.is_machine_key(key) and not require_yes(
                    args,
                    "tt config set",
                    f"set machine setting {key} in {_tilde(path)}",
                ):
                    return AGENT_REFUSAL_CODE
                write_setting(kind, path, key, value)
                print(f"{key} = {_display(value)}")
            elif action == "unset":
                if settings.is_machine_key(key) and not require_yes(
                    args,
                    "tt config unset",
                    f"unset machine setting {key} in {_tilde(path)}",
                ):
                    return AGENT_REFUSAL_CODE
                if not settings.unset_value(path, key):
                    print(f"{key} was not set in the {kind} settings file.")
            else:
                if kind == "local" and settings._git_tracks(path):
                    raise ValueError("tt.local.toml is tracked; untrack it before initializing")
                if kind == "local" and settings.git_unchecked(path):
                    raise ValueError(
                        "tt.local.toml is inside a git repository and git could not be asked "
                        "whether the file is committed; install git or repair the repository, "
                        "or use --global"
                    )
                created = not path.exists()
                if (
                    kind == "local"
                    and created
                    and not require_yes(
                        args,
                        "tt config init --local",
                        f"create and trust {_tilde(path)}",
                    )
                ):
                    return AGENT_REFUSAL_CODE
                if kind == "local":
                    _ignore_local(path.parent)
                if created:
                    private_mkdir(path.parent)
                    with path.open("x", encoding="utf-8", newline="\n") as handle:
                        handle.write(settings.template(kind))
                else:
                    print("Settings file already exists; kept its contents.")
                if kind == "local" and created:
                    # Only a file this command wrote is approved. One that was
                    # already here may have come with the project.
                    settings.trust_project(path.parent)
                    print("Approved this project's local machine settings.")
                elif kind == "local" and not settings.is_trusted(path.parent):
                    print(
                        "This project has not been approved on this machine, so the machine "
                        f"settings in {settings.LOCAL_FILE} are ignored. Read the file, then "
                        "run 'tt config trust'."
                    )
            print(f"{kind}: {_tilde(path)}")
        elif action == "validate":
            problems = _validate(effective)
            for problem in problems:
                print(problem)
            if not problems:
                print("Settings are valid.")
            return int(bool(problems))
    except (ValueError, OSError) as exc:
        raise SystemExit(f"tt config: {exc}") from None
    return 0


_CONFIG_EXAMPLES = {
    "show": "example:\n  tt config show --origin",
    "path": "example:\n  tt config path",
    "get": "example:\n  tt config get store",
    "set": "example:\n  tt config set energy.country GBR",
    "unset": "example:\n  tt config unset energy.country",
    "init": "example:\n  tt config init --project",
    "validate": "example:\n  tt config validate",
    "trust": "example:\n  tt config trust",
    "untrust": "example:\n  tt config untrust",
}


def register(sub: Any) -> None:
    parser = sub.add_parser(
        "config",
        help="inspect and edit layered settings",
        epilog="examples:\n  tt config show\n  tt config set energy.country GBR",
    )
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("show", "path", "get", "set", "unset", "init", "validate", "trust", "untrust"):
        p = actions.add_parser(name, epilog=_CONFIG_EXAMPLES[name])
        p.set_defaults(func=cmd_config)
        if name == "show":
            p.add_argument("--json", action="store_true")
            p.add_argument("--origin", action="store_true")
        if name in ("get", "set", "unset"):
            p.add_argument("key", metavar="KEY")
        if name == "set":
            p.add_argument("value", metavar="VALUE")
        if name in ("set", "unset", "init"):
            group = p.add_mutually_exclusive_group()
            for kind in ("global", "project", "local"):
                group.add_argument("--" + kind, dest="target", action="store_const", const=kind)
        if name in ("set", "unset", "init", "trust", "untrust"):
            p.add_argument(
                "--yes",
                action="store_true",
                help="confirm changing machine configuration in agent mode",
            )
