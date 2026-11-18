"""`tt promote`, `tt models` and `tt models-rm`. Wired in with `register(sub)`.

Helpers from `cli.py` are imported inside the handlers so that `cli.py` can import
this module at the top without a circular import.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from ..store import registry
from .guard import AGENT_REFUSAL_CODE, agent_mode, require_yes


def _backend(model: dict) -> str:
    return (model.get("lineage") or {}).get("backend") or "-"


def _short_run(model: dict) -> str:
    return str(model.get("run_id") or "-")[-9:]


def _commit(model: dict) -> str:
    lineage = model.get("lineage") or {}
    commit = lineage.get("commit")
    if not commit:
        return "-"
    return commit[:10] + ("+" if lineage.get("dirty") else "")


def cmd_promote(args: argparse.Namespace) -> int:
    from .cli import _resolve

    reader = _resolve(args.run)
    try:
        model = registry.promote(
            reader,
            args.name,
            checkpoint=args.checkpoint,
            metric=args.metric,
            mode=args.mode,
            note=args.note,
        )
        path = registry.get_model(model["name"], model["version"])["path"]
    except (ValueError, LookupError) as exc:
        raise SystemExit(f"tt promote: {exc}") from None
    print(f"registered {model['name']} v{model['version']} from run {model['run_id']} "
          f"step {model['step']}")  # fmt: skip
    print(path)
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    from .cli import _fmt_number, _fmt_time, _table

    if args.name is None:
        models = registry.list_models()
        if args.json:
            print(json.dumps(models, default=str))
            return 0
        if not models:
            print("no models registered")
            return 0
        rows: list[list[Any]] = []
        for item in models:
            latest = item["latest"]
            rows.append(
                [
                    item["name"],
                    len(item["versions"]),
                    f"v{latest.get('version', item['versions'][-1])}",
                    latest.get("step", "-"),
                    _short_run(latest),
                    _backend(latest),
                    _fmt_time(latest.get("created")),
                ]
            )
        headers = ["NAME", "VERSIONS", "LATEST", "STEP", "RUN", "BACKEND", "CREATED"]
        print(_table(headers, rows))
        return 0

    try:
        listing = next((m for m in registry.list_models() if m["name"] == args.name), None)
        if listing is None:
            raise LookupError(f"no model named {args.name!r}")
        versions = [registry.get_model(args.name, v) for v in listing["versions"]]
    except LookupError as exc:
        raise SystemExit(f"tt models: {exc}") from None
    if args.json:
        print(json.dumps(versions, default=str))
        return 0
    rows = []
    for model in versions:
        metrics = " ".join(f"{k}={_fmt_number(v)}" for k, v in (model.get("metrics") or {}).items())
        rows.append(
            [
                f"v{model.get('version')}",
                model.get("step", "-"),
                _short_run(model),
                _backend(model),
                (model.get("lineage") or {}).get("framework") or "-",
                _commit(model),
                _fmt_time(model.get("created")),
                metrics or "-",
            ]
        )
    headers = ["VERSION", "STEP", "RUN", "BACKEND", "FRAMEWORK", "COMMIT", "CREATED", "METRICS"]
    print(_table(headers, rows))
    for model in versions:
        if model.get("note"):
            print(f"v{model.get('version')} note: {model['note']}")
    return 0


def cmd_models_rm(args: argparse.Namespace) -> int:
    try:
        # Look up first so an unknown name or version is reported before the --yes check.
        registry.get_model(args.name, args.version)
        what = (
            f"{args.name} v{args.version}"
            if args.version is not None
            else (f"every version of {args.name}")
        )
        if agent_mode():
            if not require_yes(args, "tt models-rm", f"delete {what}"):
                return AGENT_REFUSAL_CODE
        elif not args.yes:
            print(f"tt models-rm: refusing to delete {what} without --yes", file=sys.stderr)
            return 1
        removed = registry.remove_model(args.name, args.version)
    except LookupError as exc:
        raise SystemExit(f"tt models-rm: {exc}") from None
    print(f"removed {removed} version(s) of {args.name}")
    return 0


def register(sub: Any) -> None:
    """Add the registry commands to the subparsers object from `build_parser()`."""
    p = sub.add_parser(
        "promote",
        help="register a run's checkpoint as a named model version",
        epilog="example:\n  tt promote latest --as mnist-vae --metric val/loss",
    )
    p.add_argument("run")
    p.add_argument("--as", dest="name", required=True, metavar="NAME", help="model name")
    p.add_argument(
        "--checkpoint",
        default="latest",
        help="latest (default), a step number, or a checkpoint file name",
    )
    p.add_argument("--metric", help="pick the checkpoint with the best value of this metric")
    p.add_argument("--mode", choices=("min", "max"), default="min")
    p.add_argument("--note", default="", help="free-text note stored with the version")
    p.set_defaults(func=cmd_promote)

    p = sub.add_parser(
        "models",
        help="list registered models, or the versions of one",
        epilog="examples:\n  tt models\n  tt models mnist-vae",
    )
    p.add_argument("name", nargs="?")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser(
        "models-rm",
        help="delete a model version, or every version",
        epilog="example:\n  tt models-rm mnist-vae --version 1 --yes",
    )
    p.add_argument("name")
    p.add_argument("--version", type=int)
    p.add_argument("--yes", action="store_true", help="confirm the deletion")
    p.set_defaults(func=cmd_models_rm)
