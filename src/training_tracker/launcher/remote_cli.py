"""`tt remote` and `tt pull`: name remote stores, and copy their runs into this one.

    tt remote add NAME URL     ssh://[user@]host[:port]/path or colab://SESSION/path
    tt remote ls               the remotes, with what was pulled from each and when
    tt remote rm NAME          forget a remote; the runs already pulled stay
    tt pull NAME|URL           copy what is new; --follow keeps doing it

docs/remote.md describes the design, and the security rules it keeps.
"""

from __future__ import annotations

import argparse
import re
import signal
import sys
import time
from typing import Any

from .. import settings
from ..paths import tt_home
from ..remote.pull import (
    MAX_FILE_BYTES,
    MAX_PULL_BYTES,
    PullError,
    _load_state,
    _state_path,
    follow,
    pull_once,
)
from ..remote.transport import Remote, parse_url
from .config_cli import target_file, write_setting
from .guard import AGENT_REFUSAL_CODE, require_yes

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def _bytes(count: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if count < 1024 or unit == "GB":
            return f"{count:.0f} {unit}" if unit == "B" else f"{count:.1f} {unit}"
        count /= 1024
    return f"{count} B"


def _configured() -> dict[str, str]:
    remotes = settings.load(refresh=True, quiet=True).get("remotes") or {}
    return remotes if isinstance(remotes, dict) else {}


def resolve(spec: str) -> Remote:
    """A remote by its name in the settings, or a URL given directly."""
    if "://" in spec:
        return parse_url(spec)
    url = _configured().get(spec)
    if not url:
        raise ValueError(f"no remote named {spec!r}; add one with 'tt remote add {spec} URL'")
    return parse_url(url, name=spec)


def cmd_remote(args: argparse.Namespace) -> int:
    from .cli import _fmt_time, _table, _tilde

    try:
        if args.action == "add":
            if not _NAME.fullmatch(args.name):
                raise ValueError("a remote name is letters, digits, '-' and '_', up to 64")
            remote = parse_url(args.url, name=args.name)
            key = f"remotes.{args.name}"
            kind, path = target_file(args.target, key)
            if not require_yes(
                args,
                "tt remote add",
                f"add remote {args.name} ({remote.label()}) in {kind} settings ({_tilde(path)})",
            ):
                return AGENT_REFUSAL_CODE
            write_setting(kind, path, key, args.url.strip())
            print(f"Added remote {args.name}: {remote.label()}")
            print(f"{kind}: {_tilde(path)}")
        elif args.action == "ls":
            remotes = _configured()
            if not remotes:
                print("No remotes. Add one with 'tt remote add NAME URL'.")
                return 0
            rows = []
            for name, url in sorted(remotes.items()):
                try:
                    remote = parse_url(url, name=name)
                except ValueError as exc:
                    rows.append([name, url, "-", f"unusable: {exc}"])
                    continue
                state = _load_state(_state_path(tt_home(), remote), remote)
                pulled = state.get("pulled_at")
                rows.append([name, remote.label(), len(state["runs"]),
                             _fmt_time(pulled) if pulled else "never"])  # fmt: skip
            print(_table(["NAME", "URL", "RUNS", "LAST PULL"], rows))
        elif args.action == "rm":
            if not require_yes(
                args,
                "tt remote rm",
                f"remove configured remote {args.name!r} from settings",
            ):
                return AGENT_REFUSAL_CODE
            key = f"remotes.{args.name}"
            removed = False
            for kind in ("local", "global"):
                _, path = target_file(kind, key)
                if path.exists() and settings.unset_value(path, key):
                    print(f"Removed the setting {key} ({kind}).")
                    removed = True
            if not removed:
                raise ValueError(f"no remote named {args.name!r}")
            print("Runs already pulled from it stay in the store.")
    except (ValueError, OSError) as exc:
        raise SystemExit(f"tt remote: {exc}") from None
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    try:
        remote = resolve(args.remote)
    except ValueError as exc:
        raise SystemExit(f"tt pull: {exc}") from None
    if not require_yes(
        args,
        "tt pull",
        f"connect to remote {remote.label()} and pull runs into the local store",
    ):
        return AGENT_REFUSAL_CODE
    left: dict[str, int] = {}
    options: dict[str, Any] = {
        "runs": args.run or None,
        "checkpoints": args.checkpoints,
        "left_behind": left,
    }
    said: list[tuple[int, int]] = []  # the counts last announced, so following repeats nothing

    def say_left(final: bool = False) -> None:
        # With --checkpoints a file too big to copy is already named where it is left out.
        now = (left.get("files", 0), 0 if args.checkpoints else left.get("too_big", 0))
        if now == (0, 0) or (not final and said and said[-1] == now):
            return
        said[:] = [now]
        if now[0]:
            print(
                f"[tt] {now[0]} checkpoint file(s) ({_bytes(left['bytes'])}) stayed on the "
                "remote and were not copied; `tt pull --checkpoints` copies them.",
                flush=True,
            )
        if now[1]:
            print(
                f"[tt] {now[1]} checkpoint file(s) are over the size limit and stay on the "
                "remote; `tt pull` cannot copy them.",
                flush=True,
            )

    told: set[tuple[str, str]] = set()

    def report(changed: dict[str, dict[str, Any]] | None, error: str | None) -> None:
        stamp = time.strftime("%H:%M:%S")
        if error:
            print(f"[tt] {stamp} pull failed: {error}", file=sys.stderr, flush=True)
            return
        for run, entry in sorted((changed or {}).items()):
            if entry["files"]:
                print(f"[tt] {stamp} {run}: {entry['files']} file(s), {_bytes(entry['bytes'])}",
                      flush=True)  # fmt: skip
            for rel, size in entry.get("skipped") or []:
                # Said once: while following, the same file is left out on every pull.
                if (run, rel) not in told:
                    told.add((run, rel))
                    why = (
                        f"it is over the {_bytes(MAX_FILE_BYTES)} one pull brings of one file"
                        if size > MAX_FILE_BYTES
                        else "a pull brings no file of that name"
                    )
                    print(f"[tt] {stamp} {run}: {rel} ({_bytes(size)}) was not copied: {why}",
                          file=sys.stderr, flush=True)  # fmt: skip
            # While following, the next pull brings the rest without being asked.
            if entry.get("more") and not args.follow:
                # Either reason: a file that can never be read is said on every pull.
                print(f"[tt] {stamp} {run}: there is more than the {_bytes(MAX_PULL_BYTES)} one "
                      "pull brings, or a file there could not be read this time. This run "
                      "and those after it are not whole yet: run tt pull again",
                      file=sys.stderr, flush=True)  # fmt: skip
        if not changed and not args.follow:
            print("[tt] nothing new")
        if args.follow:
            say_left()

    if not args.follow:
        try:
            report(pull_once(remote, **options), None)
        except PullError as exc:
            raise SystemExit(f"tt pull: {exc}") from None
        say_left(final=True)
        return 0

    stopping = []

    def stop(*_: Any) -> None:
        stopping.append(True)

    signal.signal(signal.SIGTERM, stop)
    print(f"[tt] following {remote.label()} every {args.interval:g} s; Ctrl+C to stop", flush=True)
    try:
        code = follow(
            remote, report, interval=args.interval, stop=lambda: bool(stopping), **options
        )
    except KeyboardInterrupt:
        code = 0
    say_left(final=True)
    return code


def register(sub: Any) -> None:
    p = sub.add_parser(
        "remote",
        help="name remote stores that tt pull copies runs from",
        epilog=(
            "examples:\n  tt remote add lab ssh://me@lab-box/~/.training-tracker\n  tt remote ls"
        ),
    )
    actions = p.add_subparsers(dest="action", required=True)
    add = actions.add_parser(
        "add",
        help="ssh://[user@]host[:port]/path or colab://SESSION/path",
        epilog="example:\n  tt remote add lab ssh://me@lab-box/~/.training-tracker",
    )
    add.add_argument("name", metavar="NAME")
    add.add_argument("url", metavar="URL")
    group = add.add_mutually_exclusive_group()
    for kind in ("global", "local"):
        group.add_argument("--" + kind, dest="target", action="store_const", const=kind)
    add.add_argument("--yes", action="store_true", help="confirm adding a remote in agent mode")
    actions.add_parser(
        "ls",
        help="list the remotes and when each was last pulled",
        epilog="example:\n  tt remote ls",
    )
    rm = actions.add_parser(
        "rm",
        help="forget a remote; its pulled runs stay",
        epilog="example:\n  tt remote rm lab",
    )
    rm.add_argument("name", metavar="NAME")
    rm.add_argument("--yes", action="store_true", help="confirm removing a remote in agent mode")
    p.set_defaults(func=cmd_remote)

    p = sub.add_parser(
        "pull",
        help="copy new runs and new data from a remote store",
        epilog="examples:\n  tt pull lab\n  tt pull lab --follow",
    )
    p.add_argument("remote", metavar="NAME|URL", help="a name from tt remote ls, or a URL")
    p.add_argument("--follow", action="store_true", help="keep pulling while runs are live")
    p.add_argument("--interval", type=float, default=10.0, metavar="SECONDS",
                   help="seconds between pulls with --follow (default 10)")  # fmt: skip
    p.add_argument("--run", action="append", metavar="RUN_ID", help="only this run (repeatable)")
    p.add_argument("--checkpoints", action="store_true", help="copy checkpoint files too")
    p.add_argument(
        "--yes", action="store_true", help="confirm connecting to the remote in agent mode"
    )
    p.set_defaults(func=cmd_pull)
