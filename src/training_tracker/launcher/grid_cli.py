"""Inspect the selected region's opt-in daily generation mix."""

from __future__ import annotations

import argparse
import time
from datetime import UTC, date, datetime
from typing import Any

from .. import settings
from .read_cli import ReadError, json_document


def _summary(rows: list, plan: dict) -> dict | None:
    from ..store import grid

    if not rows:
        return None
    duration = sum(r[1] - r[0] for r in rows)
    shares = {}
    intensity = 0
    scopes, methods, bases = set(), set(), set()
    for row in rows:
        weight = (row[1] - row[0]) / duration
        info = grid.interval_intensity(row, plan)
        for source, share in row[2].items():
            shares[source] = shares.get(source, 0) + share * weight
        intensity += info["g_co2e_per_kwh"] * weight
        scopes.add(info["scope"])
        methods.add(info["method"])
        bases.add(info["basis"])
    return {
        "shares": shares,
        "g_co2e_per_kwh": intensity,
        "scope": " + ".join(sorted(scopes)),
        "method": "; ".join(sorted(methods)),
        "basis": "; ".join(sorted(bases)),
    }


def cmd_grid(args: argparse.Namespace) -> int:
    # Here, not at the top: their network code is not needed to start tt.
    from ..store import grid, regions

    cfg = settings.load().section("energy")
    code = args.region if args.region is not None else cfg.get("region") or cfg.get("country")
    try:
        day = date.fromisoformat(args.date) if args.date else datetime.now(UTC).date()
        if args.date and str(day) != args.date:
            raise ValueError("date must be YYYY-MM-DD")
        plan = regions.resolve(code) if code else None
    except ValueError as exc:
        raise ReadError(f"tt grid: {exc}") from None
    if plan is None:
        message = "No region is set. Use tt region list, then tt region set CODE."
        print(json_document({"region": None, "message": message}) if args.json else message)
        return 0
    enabled = bool(cfg.get("live") or args.live)
    live = plan["mix"]["live"]
    yearly = grid.account(plan, 1, "configuration", False, None)
    entry = None
    if enabled and live:
        try:
            entry = grid.get_day(live["source"], day, refresh=args.refresh, required=True)
        except ValueError as exc:
            raise ReadError(f"tt grid: {exc}.", "error", 1) from None
    rows = entry["intervals"] if entry else []
    now = time.time()
    current_rows = [r for r in rows if r[0] <= now < r[1]]
    if not live:
        message = "No live source covers this region: these are its yearly figures."
    elif not enabled:
        message = (
            "A live mix exists for this region and is off. "
            "Use tt config set energy.live true, or tt grid --live for one call."
        )
    elif args.live and not cfg.get("live") and entry:
        how = "used cached" if entry.get("cached") else "fetched"
        message = f"This call {how} live data; energy.live is still off."
    else:
        message = None
    # The interval that holds this moment is often not published yet: the last one that is
    # published stands in for "now", with its time, so that the column is never empty.
    latest_rows = current_rows or ([max(rows, key=lambda r: r[0])] if rows else [])
    latest = _summary(latest_rows, plan)
    if latest:
        latest["from"], latest["to"] = latest_rows[0][0], latest_rows[0][1]
    payload = {
        "region": plan["region"],
        "date": str(day),
        "live": entry,
        "level": live["level"] if entry else yearly["mix"]["level"],
        "current": _summary(current_rows, plan),
        "latest": latest,
        "mean": _summary(rows, plan),
        "yearly": yearly,
        "message": message,
    }
    if args.json:
        print(json_document(payload))
        return 0
    region = plan["region"]
    print(f"{region['name']} ({region['code']}), {day} (UTC)")
    year_mix = yearly["mix"]
    yearly_shares = {row["source"]: row["share"] for row in yearly.get("by_source") or []}
    yearly_intensity = yearly["emissions"]["g_co2e_per_kwh"]
    provenance = yearly.get("provenance") or [{}]
    country = provenance[0].get("area") or year_mix["from"]
    year = str(year_mix["period"]).removeprefix("year ")
    yearly_head = f"yearly, {country} {year}"
    if entry:
        mean = payload["mean"]
        at = datetime.fromtimestamp(latest["from"], UTC).strftime("%H:%M")
        print(
            f"Live mix from {entry['provider']}, at the level of the {payload['level']}: "
            f"{entry['kind']}."
        )
        print()
        print(
            f"  {'source':<18} {'latest (' + at + ')':>15} {'mean of the day':>16}   {yearly_head}"
        )
        names = sorted(
            set(mean["shares"]) | set(yearly_shares),
            key=lambda name: (-mean["shares"].get(name, 0.0), -yearly_shares.get(name, 0.0)),
        )
        for name in names:
            cells = [
                f"{shares[name]:.1%}" if name in shares else "-"
                for shares in (latest["shares"], mean["shares"], yearly_shares)
            ]
            print(f"  {name:<18} {cells[0]:>15} {cells[1]:>16}   {cells[2]:>8}")
        year_cell = "-" if yearly_intensity is None else f"{yearly_intensity:.0f}"
        print(
            f"  {'g CO2e per kWh':<18} {latest['g_co2e_per_kwh']:>15.0f} "
            f"{mean['g_co2e_per_kwh']:>16.0f}   {year_cell:>8}"
        )
        print()
        print(f"Live intensity: {mean['scope']}; {mean['basis']}; {mean['method']}.")
        if "operational" in mean["scope"]:
            print(
                "Yearly intensity: life-cycle (building and fuelling the plants included), of "
                "everything generated in the country. The two are not the same quantity."
            )
        else:
            print(
                "Yearly intensity: life-cycle too, but of the whole year's generation: the "
                "difference is the hour, not the method."
            )
        fetched = datetime.fromtimestamp(entry["fetched_at"], UTC).strftime("%Y-%m-%d %H:%M UTC")
        state = (
            "the day is complete and is not fetched again"
            if entry["complete"]
            else "the day is not complete yet and is asked for again later"
        )
        print(f"Fetched {fetched}; {state}.")
        if entry.get("note"):
            print(entry["note"])
        print(entry["attribution"])
    else:
        print(f"Yearly mix of {country} ({year}), life-cycle:")
        print()
        for row in yearly.get("by_source") or []:
            print(f"  {row['source']:<18} {row['share']:>7.1%}")
        if yearly_intensity is not None:
            print(f"  {'g CO2e per kWh':<18} {yearly_intensity:>7.0f}")
        print()
    for item in yearly.get("provenance") or []:
        year = f", {item['year']}" if item.get("year") else ""
        print(f"{item['provider']}{year}, {item['licence']}")
    if message:
        print(message)
    return 0


def register(sub: Any) -> None:
    parser = sub.add_parser(
        "grid",
        help="the region's live generation mix beside its yearly figures",
        description=(
            "Show the mix now and the mean of a UTC day. "
            "Live fetches require energy.live or --live."
        ),
        epilog=(
            "examples:\n  tt grid\n  tt grid --region GBR/13 --live\n"
            "  tt grid --date 2026-11-18 --json"
        ),
    )
    parser.add_argument("--region", metavar="CODE", help="region for this call only")
    parser.add_argument("--date", metavar="YYYY-MM-DD", help="UTC day (default: today)")
    parser.add_argument("--live", action="store_true", help="allow live data for this call")
    parser.add_argument(
        "--refresh", action="store_true", help="refresh an incomplete day unless offline"
    )
    parser.add_argument("--json", action="store_true", help="print strict JSON")
    parser.set_defaults(func=cmd_grid)
