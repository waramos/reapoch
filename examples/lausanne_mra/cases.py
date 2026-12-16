"""What a run's per-case results show that its scalars do not: an experiment, not a format.

    python cases.py test_subjects.json           # one run: proportions, ties, sizes, worst cases
    python cases.py before.json after.json       # two runs over the same cases: what flipped

It reads the `test_subjects.json` that train.py writes and only prints; nothing is written into
a run. `flatten` alone knows that file. `summarise` works on two plain tables (the cases, and the
items inside them) and is told through `Roles` which column plays which part, so that it can be
tried on another task; `pair` flattens two files and then uses the same roles.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any

Row = dict[str, Any]


@dataclass(frozen=True)
class Roles:
    """Which column plays which part; the defaults name the tables `flatten` makes."""

    case: str = "subject"  # cases: the id
    score: str = "top_score"  # cases: what ranks them
    positive: str = "has_lesion"  # cases: the truth
    hit: str = "found"  # cases: a positive one the decision got right
    alarms: str = "false_positives"  # cases: how many false alarms
    parent: str = "subject"  # items: the id of the case they lie in
    item: tuple[str, ...] = ("scan", "position")  # items: the rest of their key
    size: str = "extent_mm"  # items: how large
    peak: str = "max_prob"  # items: the highest score inside, when recorded
    item_hit: str = "found"  # items: found or missed
    cases: str = "subjects"
    items: str = "lesions"
    unit: str = "mm"


def flatten(document: Row) -> tuple[list[Row], list[Row]]:
    """One row per subject and one per lesion of a `test_subjects.json`; other keys are ignored.

    Lesion records carry no id: within a scan they follow the annotation's lesion numbers, so
    the position in the scan's list is the last part of a lesion's key.
    """
    subjects, lesions = [], []
    for subject in document.get("subjects", []):
        scans = subject.get("scans", [])
        for scan in scans:
            for position, lesion in enumerate(scan.get("lesion_list", [])):
                lesions.append(
                    {
                        "subject": subject["subject"],
                        "scan": scan["scan"],
                        "position": position,
                        "extent_mm": lesion["extent_mm"],
                        "max_prob": lesion.get("max_prob"),
                        "found": bool(lesion["found"]),
                    }
                )
        total = {k: sum(s[k] for s in scans) for k in ("lesions", "detected", "false_positives")}
        subjects.append(
            {
                "subject": subject["subject"],
                "group": subject.get("group"),
                "has_lesion": total["lesions"] > 0,
                "top_score": max((scan["max_prob"] for scan in scans), default=0.0),
                **total,
                "found": total["detected"] > 0,
            }
        )
    return subjects, lesions


def wilson(k: int, n: int, z: float = 1.96) -> Row:
    """`k` of `n` with its Wilson score interval, which stays inside 0..1 at small counts."""
    if n == 0:
        return {"k": k, "n": n, "low": None, "high": None}
    p, scale = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return {"k": k, "n": n, "low": max(0.0, centre - half), "high": min(1.0, centre + half)}


def sign_test(down: int, up: int, alpha: float = 0.05) -> Row:
    """Exact two-sided sign test on changes that went one way or the other.

    `needed` is the fewest changes, all one way, that reach p < alpha: below it no outcome
    could have shown a difference, whatever was observed.
    """
    flips = down + up
    tail = sum(math.comb(flips, i) for i in range(min(down, up) + 1))
    needed = math.floor(math.log2(2 / alpha)) + 1
    p = min(1.0, 2 * tail / 2**flips)
    return {"down": down, "up": up, "flips": flips, "p": p, "alpha": alpha, "needed": needed}


def _label(row: Row, roles: Roles) -> str:
    return " / ".join(str(row[column]) for column in (roles.parent, *roles.item))


def summarise(
    cases: list[Row],
    items: list[Row],
    *,
    threshold: float = 0.5,
    resolution: float = 0.01,
    bands: tuple[float, ...] = (5.0, 7.0, 10.0),
    top: int = 5,
    roles: Roles = Roles(),
) -> Row:
    """Plain values about one run's cases and items, for `print_summary` or as JSON.

    `threshold` must be the run's own: the file does not record it, and it is used here only to
    sort the missed items' peaks. Scores closer than `resolution` are treated as tied.
    """
    r = roles
    positive = [c for c in cases if c[r.positive]]
    negative = [c for c in cases if not c[r.positive]]
    found = [i for i in items if i[r.item_hit]]
    missed = [i for i in items if not i[r.item_hit]]

    def clusters(values: list[float]) -> tuple[list[Row], int]:
        """The largest groups of values each closer than the resolution to the one before it.

        Not values rounded to a grid: a grid's edge splits a group that straddles it, and on
        the first real file made 0.09 and 0.10 of one value. The second result is how many
        values stand alone.
        """
        groups: list[list[float]] = []
        for value in sorted(values):
            if groups and value - groups[-1][-1] < resolution:
                groups[-1].append(value)
            else:
                groups.append([value])
        shared = sorted((g for g in groups if len(g) > 1), key=lambda g: (-len(g), g[0]))
        rows = [{"low": g[0], "high": g[-1], "count": len(g)} for g in shared[:top]]
        return rows, sum(1 for g in groups if len(g) == 1)

    def within(rows: list[Row], low: float | None, high: float | None) -> int:
        sizes = [i[r.size] for i in rows]
        return sum(1 for s in sizes if (low is None or s >= low) and (high is None or s < high))

    scores = [c[r.score] for c in cases]
    common, alone = clusters(scores)
    gaps = [p[r.score] - n[r.score] for p in positive for n in negative]
    clear = sum(1 for gap in gaps if gap >= resolution)
    close = sum(1 for gap in gaps if abs(gap) < resolution)
    wins = sum(1 for gap in gaps if gap > 0) + 0.5 * sum(1 for gap in gaps if gap == 0)
    ties = {
        "exact": sum(n for n in Counter(scores).values() if n > 1),
        "common": [
            {**row, "positive": sum(1 for c in positive if row["low"] <= c[r.score] <= row["high"])}
            for row in common
        ],
        "alone": alone,
        "pairs": len(gaps),
        "close_pairs": close,
        "close_wins": sum(1 for gap in gaps if 0 < gap < resolution),
        "clear_pairs": len(gaps) - close,
        "clear_wins": clear,
        # The range is what the ranking could have been had every close pair gone against the
        # positive case, or for it: differences below the resolution decide nothing.
        "auc": wins / len(gaps) if gaps else None,
        "auc_low": clear / len(gaps) if gaps else None,
        "auc_high": (clear + close) / len(gaps) if gaps else None,
    }

    smallest = min((i[r.size] for i in found), default=None)
    sizes = {
        "smallest_found": smallest,
        "largest_missed": max((i[r.size] for i in missed), default=None),
        "missed_no_smaller_than_a_found": sum(
            1 for i in missed if smallest is not None and i[r.size] >= smallest
        ),
        "bands": [
            {
                "from": low,
                "to": high,
                "found": within(found, low, high),
                "n": within(items, low, high),
            }
            for low, high in pairwise([None, *bands, None])
        ],
    }

    peaks = None
    if any(i.get(r.peak) is not None for i in items):
        values = [i[r.peak] for i in missed if i.get(r.peak) is not None]
        seen = [value for value in values if value >= resolution]
        common, alone = clusters(seen)
        peaks = {
            "missed": len(missed),
            "with_peak": len(values),
            "nothing": len(values) - len(seen),
            "below": sum(1 for value in seen if value <= threshold),
            "above": sum(1 for value in seen if value > threshold),
            "highest": max(values, default=None),
            "common": common,
            "alone": alone,
        }

    alarmed = [c for c in cases if c[r.alarms]]
    return {
        "names": {"cases": r.cases, "items": r.items, "unit": r.unit},
        "threshold": threshold,
        "resolution": resolution,
        "cases": len(cases),
        "positive": len(positive),
        "negative": len(negative),
        "items": len(items),
        "most_items_in_one_case": max(Counter(i[r.parent] for i in items).values(), default=0),
        "item_sensitivity": wilson(len(found), len(items)),
        "case_sensitivity": wilson(sum(1 for c in positive if c[r.hit]), len(positive)),
        "alarms": {
            "total": sum(c[r.alarms] for c in cases),
            "cases_with_any": len(alarmed),
            "in_negatives": sum(c[r.alarms] for c in negative),
            "negatives_with_any": sum(1 for c in alarmed if not c[r.positive]),
            "most": max((c[r.alarms] for c in cases), default=0),
        },
        "ties": ties,
        "sizes": sizes,
        "peaks": peaks,
        "worst": {
            "missed": [
                {"item": _label(i, r), "size": i[r.size], "peak": i.get(r.peak)}
                for i in sorted(missed, key=lambda i: -i[r.size])[:top]
            ],
            "negatives": [
                {"case": c[r.case], "score": c[r.score], "alarms": c[r.alarms]}
                for c in sorted(negative, key=lambda c: -c[r.score])[:top]
            ],
        },
    }


def _ratio(proportion: Row) -> str:
    if proportion["n"] == 0:
        return "0 of 0"
    low, high = 100 * proportion["low"], 100 * proportion["high"]
    return f"{proportion['k']} of {proportion['n']} (95% interval {low:.1f}% to {high:.1f}%)"


def print_summary(s: Row, file: Any = None) -> None:
    """The summary as text: proportions as k of n, counts alone where an interval would mislead."""
    say = partial(print, file=file)
    cases, items, unit = (s["names"][key] for key in ("cases", "items", "unit"))
    a, t, z, p = s["alarms"], s["ties"], s["sizes"], s["peaks"]

    def tally(rows: list[Row], alone: int, extra: str = "") -> None:
        for row in rows:
            low, high = f"{row['low']:.4g}", f"{row['high']:.4g}"
            span = low if low == high else f"{low} to {high}"
            say(f"    {span} x{row['count']}" + extra.format(**row))
        say(f"    {alone} alone")

    say(
        f"{s['cases']} {cases} ({s['positive']} positive, {s['negative']} negative), "
        f"{s['items']} {items}; threshold {s['threshold']}, resolution {s['resolution']}"
    )
    say("\nProportions (k of n, Wilson interval)")
    say(f"  {items} found: {_ratio(s['item_sensitivity'])}")
    say(f"    taken as independent, though up to {s['most_items_in_one_case']} share a case")
    say(f"  positive {cases} with one found: {_ratio(s['case_sensitivity'])}")
    say(
        f"  false positives: {a['total']} in {a['cases_with_any']} of {s['cases']} {cases}, "
        f"at most {a['most']} in one (counts: a rate per case has no such interval)"
    )
    say(
        f"    {a['in_negatives']} of them in {a['negatives_with_any']} of {s['negative']} "
        f"negative {cases}"
    )
    say(f"\nTies in the score that ranks the {cases}")
    say(f"  exactly equal to another: {t['exact']} of {s['cases']}")
    say(f"  groups within {s['resolution']} of a neighbour:")
    tally(t["common"], t["alone"], " ({positive} positive)")
    if t["pairs"]:
        higher = "the positive is the higher in"
        say(f"  pairs of a positive and a negative: {t['pairs']}")
        say(f"    closer than {s['resolution']}: {higher} {t['close_wins']} of {t['close_pairs']}")
        say(f"    further apart: {higher} {t['clear_wins']} of {t['clear_pairs']}")
        say(
            f"  AUC {t['auc']:.3f} as ranked; anywhere from {t['auc_low']:.3f} to "
            f"{t['auc_high']:.3f} had the close pairs all gone one way"
        )
    else:
        say("  no pairs of a positive and a negative: no AUC")
    say(f"\nSizes ({unit}): found beside missed")
    say(
        f"  smallest found {z['smallest_found']}, largest missed {z['largest_missed']}; "
        f"{z['missed_no_smaller_than_a_found']} missed are no smaller than the smallest found"
    )
    for band in z["bands"]:
        low, high = band["from"], band["to"]
        if high is None:
            name = "all" if low is None else f"{low:g} and over"
        else:
            name = f"under {high:g}" if low is None else f"{low:g} to {high:g}"
        say(f"  {name:<12} {band['found']} of {band['n']} found")
    if p is None:
        say(
            f"\nThis file holds no peak score inside its {items}: it cannot tell one the model "
            "never saw from one the scoring lost"
        )
    else:
        say(f"\nPeak score inside the missed {items} ({p['with_peak']} of {p['missed']} have one)")
        say(f"  nothing at all (under {s['resolution']}): {p['nothing']}")
        say(f"  seen, at or under the threshold: {p['below']}")
        say(f"  over the threshold yet not counted as found: {p['above']}")
        say(f"  those seen, in groups within {s['resolution']} (highest {p['highest']}):")
        tally(p["common"], p["alone"])
    say(f"\nLargest missed {items}")
    for row in s["worst"]["missed"]:
        peak = "" if row["peak"] is None else f"  peak {row['peak']:.4f}"
        say(f"  {row['size']:g} {unit}{peak}  {row['item']}")
    say(f"Highest-scoring negative {cases}")
    for row in s["worst"]["negatives"]:
        say(f"  {row['score']:.4f}  false positives {row['alarms']}  {row['case']}")


def _verdict(test: Row, down: str, up: str, what: str) -> str:
    if test["flips"] == 0:
        return f"No {what} changed."
    counts = (
        f"{test['flips']} {what} changed ({test['down']} {down}, {test['up']} {up}), "
        f"exact sign test p = {test['p']:.3g}"
    )
    if test["p"] < test["alpha"]:
        return f"{counts}: more {up if test['up'] > test['down'] else down} than chance explains."
    return (
        f"{counts}: nothing can be concluded about which is better; it takes at least "
        f"{test['needed']} changes all one way to reach p < {test['alpha']}."
    )


def pair(
    a: Row, b: Row, *, intersect: bool = False, alpha: float = 0.05, roles: Roles = Roles()
) -> Row:
    """Two files over the same cases: which items flipped, and whether that says anything.

    Proportions over different cases are not comparable, so unequal sets are refused unless
    `intersect` asks for what both hold. A matched item of another size is never the same item.
    """
    r = roles
    (cases_a, items_a), (cases_b, items_b) = flatten(a), flatten(b)
    first, second = ({row[r.case]: row for row in rows} for rows in (cases_a, cases_b))
    left, right = ({_label(row, r): row for row in rows} for rows in (items_a, items_b))

    def sides(one: dict[str, Row], other: dict[str, Row]) -> Row:
        return {
            "matched": len(one.keys() & other.keys()),
            "left_only": sorted(one.keys() - other.keys()),
            "right_only": sorted(other.keys() - one.keys()),
        }

    shared, both = sorted(first.keys() & second.keys()), sorted(left.keys() & right.keys())
    identical = first.keys() == second.keys() and left.keys() == right.keys()
    result: Row = {
        "names": {"cases": r.cases, "items": r.items, "unit": r.unit},
        "cases": sides(first, second),
        "items": sides(left, right),
        "truth_differs": [key for key in both if left[key][r.size] != right[key][r.size]],
        "refused": None,
        "used": "all" if identical else "intersection",
        "found": None,
        "alarms": None,
        "scores": None,
    }
    if result["truth_differs"]:
        result["refused"] = f"{len(result['truth_differs'])} matched {r.items} differ in size"
    elif not identical and not intersect:
        result["refused"] = "the files hold different sets; the intersection must be asked for"
    if result["refused"]:
        result["conclusion"] = f"Nothing is compared: not the same cases ({result['refused']})."
        return result

    outcomes = Counter((bool(left[k][r.item_hit]), bool(right[k][r.item_hit])) for k in both)
    lost, gained = outcomes[True, False], outcomes[False, True]
    result["found"] = {
        "both": outcomes[True, True],
        "lost": lost,
        "gained": gained,
        "neither": outcomes[False, False],
        "flipped": [
            {
                "item": key,
                "size": left[key][r.size],
                "change": "lost" if left[key][r.item_hit] else "gained",
            }
            for key in both
            if bool(left[key][r.item_hit]) != bool(right[key][r.item_hit])
        ],
        "test": sign_test(lost, gained, alpha),
    }
    changed = [
        {"case": key, "left": first[key][r.alarms], "right": second[key][r.alarms]}
        for key in shared
        if first[key][r.alarms] != second[key][r.alarms]
    ]
    up = sum(1 for change in changed if change["right"] > change["left"])
    result["alarms"] = {
        "left": sum(first[key][r.alarms] for key in shared),
        "right": sum(second[key][r.alarms] for key in shared),
        "up": up,
        "down": len(changed) - up,
        "changed": changed,
        "test": sign_test(len(changed) - up, up, alpha),
    }
    moved = [abs(first[key][r.score] - second[key][r.score]) for key in shared]
    result["scores"] = {
        "differ": sum(1 for m in moved if m > 0),
        "largest": max(moved, default=0.0),
    }
    if lost + gained == 0 and not changed:
        scores = result["scores"]
        same = "every score is equal too" if not scores["differ"] else "only scores differ"
        result["conclusion"] = (
            f"The two files make the same decision on every matched case and item ({same}): "
            "there is nothing to compare."
        )
    else:
        result["conclusion"] = " ".join(
            [
                _verdict(result["found"]["test"], "lost", "gained", r.items),
                _verdict(
                    result["alarms"]["test"], "down", "up", f"{r.cases}' false positive counts"
                ),
            ]
        )
        needed = result["found"]["test"]["needed"]
        if len(both) < needed:
            result["conclusion"] += f" With {len(both)} matched {r.items} no outcome could."
    return result


def print_pair(p: Row, file: Any = None) -> None:
    """The pairing as text, ending on what can and cannot be concluded."""
    say = partial(print, file=file)
    cases, items, unit = (p["names"][key] for key in ("cases", "items", "unit"))
    for name, sides in ((cases, p["cases"]), (items, p["items"])):
        say(
            f"{name}: {sides['matched']} matched, {len(sides['left_only'])} only in the first, "
            f"{len(sides['right_only'])} only in the second"
        )
        for side, where in (("left_only", "first"), ("right_only", "second")):
            if sides[side]:
                say(f"  only in the {where}: {', '.join(sides[side])}")
    if p["truth_differs"]:
        say(f"matched {items} whose size differs: {', '.join(p['truth_differs'])}")
    if p["refused"] is None:
        if p["used"] == "intersection":
            say("compared over the intersection only: neither file's own proportions apply to it")
        f, a, s = p["found"], p["alarms"], p["scores"]
        say(
            f"\n{items} found in both {f['both']}, lost {f['lost']}, gained {f['gained']}, "
            f"found in neither {f['neither']}"
        )
        for row in f["flipped"]:
            say(f"  {row['change']}: {row['item']} ({row['size']:g} {unit})")
        say(
            f"false positives {a['left']} then {a['right']}: up in {a['up']} {cases}, "
            f"down in {a['down']}"
        )
        for row in a["changed"]:
            say(f"  {row['case']}: {row['left']} then {row['right']}")
        say(f"scores differ in {s['differ']} {cases}, by at most {s['largest']:.4g}")
    say(f"\n{p['conclusion']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Per-case results of one run, or of two runs over the same cases. Only prints."
    )
    parser.add_argument(
        "files", nargs="+", type=Path, metavar="FILE", help="one file, or two to pair"
    )
    parser.add_argument("--json", action="store_true", help="print the values as JSON, not as text")
    parser.add_argument("--threshold", type=float, default=0.5, help="the run's own threshold")
    parser.add_argument("--resolution", type=float, default=0.01, help="closer scores are tied")
    parser.add_argument("--bands", default="5,7,10", help="edges of the size bands, with commas")
    parser.add_argument("--top", type=int, default=5, help="how many values and cases to name")
    parser.add_argument("--intersection", action="store_true", help="pair what both files hold")
    args = parser.parse_args(argv)
    if len(args.files) > 2:
        parser.error("one file to summarise, or two to pair")
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in args.files]
    if len(documents) == 2:
        result, show = pair(*documents, intersect=args.intersection), print_pair
    else:
        result = summarise(
            *flatten(documents[0]),
            threshold=args.threshold,
            resolution=args.resolution,
            bands=tuple(float(edge) for edge in args.bands.split(",")),
            top=args.top,
        )
        show = print_summary
    if args.json:
        print(json.dumps(result, indent=1))
    else:
        show(result)
    return 1 if result.get("refused") else 0


if __name__ == "__main__":
    raise SystemExit(main())
