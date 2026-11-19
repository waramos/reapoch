"""`tt gc`: free disk space by removing checkpoints that are no longer needed.

Without `--apply` this only reports. See `training_tracker.store.gc` for what
is kept and why.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from .. import settings
from ..paths import tt_home
from ..store import gc
from .guard import AGENT_REFUSAL_CODE, require_yes

_UNITS = ("B", "KB", "MB", "GB", "TB")
_REASONS = {
    "newest": "newest of their run",
    "best": "best of their run",
    "another run started from it": "another run started from them",
    "the run keeps one of every few": "their run was set to keep one of every few",
    "improved when saved": "they improved on every checkpoint before them",
    "no recorded hash": "no recorded hash, so their use by other runs is unknown",
}


def _size(count: float) -> str:
    for unit in _UNITS:
        if count < 1024 or unit == _UNITS[-1]:
            return f"{count:.0f} {unit}" if unit == "B" else f"{count:.1f} {unit}"
        count /= 1024
    return f"{count:.1f} {_UNITS[-1]}"


def _days(value: float) -> str:
    return f"{value:g} day" + ("" if value == 1 else "s")


def _policy(args: argparse.Namespace) -> gc.Policy:
    defaults = settings.load().section("gc")

    def pick(given: Any, name: str) -> Any:
        return defaults[name] if given is None else given

    return gc.Policy(
        older_than_days=pick(args.older_than, "older_than_days"),
        keep_last=pick(args.keep_last, "keep_last"),
        keep_best=False if args.no_keep_best else defaults["keep_best"],
        trash_days=pick(args.trash_days, "trash_days"),
        project=args.project,
    )


def _describe(policy: gc.Policy) -> str:
    keep = [f"the newest {policy.keep_last}"] if policy.keep_last else []
    if policy.keep_best:
        keep.append("the best")
    keep.append("those a run was set to keep")
    keep.append("any that another run started from")
    scope = f" of project {policy.project!r}" if policy.project else ""
    text = (
        f"Checkpoints of runs{scope} that ended more than {_days(policy.older_than_days)} ago, "
        f"keeping {', '.join(keep)}."
    )
    if policy.project is None:
        text += (
            f" Removed runs that have been in the trash for more than {_days(policy.trash_days)}."
        )
    return text


def _print_plan(found: dict[str, Any], applying: bool) -> None:
    totals = found["totals"]
    verb = "Removing" if applying else "Would remove"
    print(_describe(gc.Policy(**found["policy"])))
    print()
    projects = {name: entry for name, entry in totals["projects"].items() if entry["checkpoints"]}
    if projects:
        width = max(len("project"), *(len(name) for name in projects))
        print(f"{'project':<{width}}  {'runs':>5}  {'checkpoints':>11}  {'size':>10}")
        for name, entry in sorted(projects.items()):
            runs = sum(1 for run in found["runs"] if run["project"] == name and run["checkpoints"])
            size = _size(entry["bytes"])
            print(f"{name:<{width}}  {runs:>5}  {entry['checkpoints']:>11}  {size:>10}")
        print()
    temporary = sum(item["size"] for run in found["runs"] for item in run["temporary"])
    trash = sum(item["size"] for item in found["trash"])
    affected = sum(1 for run in found["runs"] if run["checkpoints"])
    print(f"{verb}: {totals['checkpoints']} checkpoint(s) from {affected} run(s)")
    if totals["temporary_files"]:
        print(f"{verb}: {totals['temporary_files']} leftover temporary file(s), {_size(temporary)}")
    if totals["trash"]:
        print(f"{verb}: {totals['trash']} run(s) from the trash, {_size(trash)}")
    print(f"{'Freeing' if applying else 'Would free'}: {_size(totals['bytes'])}")

    reasons: dict[str, int] = {}
    for run in found["runs"]:
        for item in run["kept"]:
            reasons[item["why"]] = reasons.get(item["why"], 0) + 1
    if reasons:
        print()
        print("Kept:")
        for why, count in sorted(reasons.items()):
            print(f"  {count} checkpoint(s): {_REASONS.get(why, why)}")
    left_alone = []
    if found["recent_runs"]:
        left_alone.append(f"{found['recent_runs']} run(s) that ended too recently")
    if found["active_runs"]:
        left_alone.append(f"{found['active_runs']} run(s) that have not ended")
    if left_alone:
        print("Left alone: " + "; ".join(left_alone) + ".")
    _print_skipped(found["skipped"])


def _print_skipped(skipped: list[dict[str, Any]]) -> None:
    if not skipped:
        return
    print()
    print("Skipped, because something was not as expected:")
    for item in skipped:
        what = " ".join(str(item[key]) for key in ("run_id", "trash", "file") if item.get(key))
        print(f"  {what}: {item['why']}")


def cmd_gc(args: argparse.Namespace) -> int:
    try:
        policy = _policy(args)
    except ValueError as exc:
        raise SystemExit(f"tt gc: {exc}") from None
    home = tt_home()
    found = gc.plan(home, policy)
    totals = found["totals"]
    if (
        args.apply
        and any(totals[k] for k in ("checkpoints", "temporary_files", "trash"))
        and not require_yes(
            args,
            "tt gc --apply",
            f"delete {totals['checkpoints']} checkpoint(s), {totals['temporary_files']} temporary "
            f"file(s) and {totals['trash']} trashed run(s) ({_size(totals['bytes'])})",
        )
    ):
        return AGENT_REFUSAL_CODE
    report: dict[str, Any] = {"applied": bool(args.apply), "plan": found}
    if args.apply:
        before = gc.tree_size(home)
        report["removed"] = gc.apply(found, home)
        report["store_bytes_before"] = before
        report["store_bytes_after"] = gc.tree_size(home)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    _print_plan(found, applying=bool(args.apply))
    print()
    if not args.apply:
        print("This was a dry run: nothing has been deleted. Run it again with --apply to delete.")
        return 0
    removed = report["removed"]
    print(
        f"Removed {removed['checkpoints']} checkpoint(s), {removed['temporary_files']} temporary "
        f"file(s) and {removed['trash']} run(s) from the trash: {_size(removed['bytes'])} freed."
    )
    print(
        f"The store was {_size(report['store_bytes_before'])} and is now "
        f"{_size(report['store_bytes_after'])}."
    )
    _print_skipped(removed["skipped"])
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser(
        "gc",
        help="free disk space: remove old checkpoints, leftovers and long-trashed runs",
        description=(
            "Report what a cleanup would remove, and remove it with --apply. For each run "
            "that ended a while ago the newest checkpoints, the best one, the ones the run "
            "was set to keep ([checkpoints] keep_every and keep_improved), and any checkpoint "
            "another run started from are kept. Runs that have not ended are never touched. "
            "Defaults come from the [gc] settings."
        ),
        epilog="examples:\n  tt gc\n  tt gc --apply",
    )
    p.add_argument("--apply", action="store_true", help="delete; without this nothing is deleted")
    p.add_argument("--older-than", type=float, metavar="DAYS", help="only runs that ended before")
    p.add_argument(
        "--keep-last",
        type=int,
        metavar="N",
        help="newest checkpoints kept per run; 0 keeps none for being new "
        "(unlike [checkpoints] keep_last = 0, which keeps every checkpoint during training)",
    )
    p.add_argument("--no-keep-best", action="store_true", help="do not keep the best checkpoint")
    p.add_argument("--trash-days", type=float, metavar="DAYS", help="empty trash older than this")
    p.add_argument("--project", metavar="NAME", help="only this project; leaves the trash alone")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument("--yes", action="store_true", help="confirm --apply deletion in agent mode")
    p.set_defaults(func=cmd_gc)
