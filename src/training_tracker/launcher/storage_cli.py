"""`tt storage`: how much disk a run takes, and how much a longer one like it would."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .._util import read_jsonl
from ..store import retention
from ..store.reader import find_run
from ..store.usage import PARTS, forecast, run_usage

# Powers of 1000, as `tt show` and the dashboard print a checkpoint's size.
_UNITS = {"": 1, "b": 1, "kb": 10**3, "mb": 10**6, "gb": 10**9, "tb": 10**12}


def _size(count: float) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if count < 1000:
            return f"{count:.0f} {unit}" if unit == "B" else f"{count:.1f} {unit}"
        count /= 1000
    return f"{count:.1f} TB"


def _bytes(text: str) -> int:
    """`120MB`, `1.5 GB` or a plain number of bytes."""
    cleaned = text.strip().lower().replace(" ", "")
    digits = cleaned.rstrip("kmgtb")
    try:
        value = float(digits) * _UNITS[cleaned[len(digits) :]]
    except (KeyError, ValueError):
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a size; write it like 120MB or 1.5GB"
        ) from None
    if value <= 0:
        raise argparse.ArgumentTypeError("the size must be above 0")
    return round(value)


def _describe(policy: dict[str, Any]) -> str:
    if policy["keep_last"] <= 0:
        return "keeping every checkpoint"
    keep = [f"the newest {policy['keep_last']}"]
    if policy["keep_every"] > 0:
        keep.append(f"one of every {policy['keep_every']}")
    if policy["keep_improved"]:
        keep.append("each that improved")
    keep.append("the best, if a metric is named")
    return "keeping " + ", ".join(keep)


def _table(rows: list[tuple[str, int, str]]) -> None:
    width = max(len(name) for name, _, _ in rows)
    for name, size, note in rows:
        print(f"  {name:<{width}}  {_size(size):>10}  {note}".rstrip())


def cmd_storage(args: argparse.Namespace) -> int:
    try:
        reader = find_run(args.run)
    except LookupError as exc:
        raise SystemExit(f"tt storage: {exc}") from None
    usage = run_usage(reader)
    present = reader.checkpoints()
    saved = len(retention.saves(read_jsonl(reader.paths.checkpoint_manifest)))
    report: dict[str, Any] = {
        "run": reader.id,
        "usage": usage,
        "checkpoints": {"kept": len(present), "saved": saved},
    }
    if args.saves is not None:
        try:
            report["forecast"] = forecast(
                reader,
                args.saves,
                keep_last=args.keep_last,
                keep_every=args.keep_every,
                keep_improved=True if args.keep_improved else None,
                checkpoint_bytes=args.checkpoint_size,
            )
        except ValueError as exc:
            raise SystemExit(f"tt storage: {exc}; use --checkpoint-size") from None
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(reader.id)
    notes = {"checkpoints": f"{len(present)} kept of {saved} saved"}
    _table(
        [(part, usage[part], notes.get(part, "")) for part in PARTS]
        + [("total", usage["total"], "")]
    )
    planned = report.get("forecast")
    if planned is None:
        return 0
    print(f"\nA run like this with {planned['saves']} saves, {_describe(planned['policy'])}:")
    each = _size(planned["checkpoint_bytes"])
    scaled = f"this run's, times {planned['saves']}/{planned['reference_saves']}"
    if not planned["reference_saves"]:
        scaled = "as in this run"
    _table(
        [
            ("checkpoints", planned["parts"]["checkpoints"],
             f"{planned['checkpoints_kept']} kept, {each} each"),
            ("metrics", planned["parts"]["metrics"], scaled),
            ("logs", planned["parts"]["logs"], scaled),
            ("artifacts", planned["parts"]["artifacts"], "as in this run"),
            ("other", planned["parts"]["other"], "as in this run"),
            ("total", planned["total"], ""),
        ]
    )  # fmt: skip
    print(f"Keeping every checkpoint would take {_size(planned['every_checkpoint'])} for them.")
    for note in planned["notes"]:
        print(f"Note: {note}.")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser(
        "storage",
        help="how much disk a run takes, and how much a longer one like it would",
        description=(
            "Print the size of each part of a run. With --saves N, also work out what a run "
            "like it would take if it saved N checkpoints: the checkpoints from the size of "
            "one and the number the retention policy keeps, the metrics and logs in "
            "proportion. A short trial run is enough to go by. The policy is the run's own "
            "unless the --keep options say otherwise; set it for real runs under [checkpoints]."
        ),
        epilog=("examples:\n  tt storage latest\n  tt storage latest --saves 100 --keep-every 10"),
    )
    p.add_argument("run", help="a run id, a unique part of one, or a run name")
    p.add_argument("--saves", type=int, metavar="N", help="checkpoint saves of the planned run")
    p.add_argument("--keep-last", type=int, metavar="N", help="newest kept; 0 keeps every one")
    p.add_argument("--keep-every", type=int, metavar="N", help="also keep every Nth save")
    p.add_argument("--keep-improved", action="store_true", help="also keep each that improved")
    p.add_argument(
        "--checkpoint-size",
        type=_bytes,
        metavar="SIZE",
        help="size of one checkpoint, such as 120MB, when the run has none or another is planned",
    )
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.set_defaults(func=cmd_storage)
