"""Inspect an explicitly configured electricity price."""

from __future__ import annotations

import argparse
import time
from datetime import UTC, date, datetime
from typing import Any

from .. import settings
from .read_cli import ReadError, json_document

_GUIDANCE = (
    "No price source is set. Use tt config set energy.price_source PROVIDER:ZONE.\n"
    "Examples: energy-charts:DE-LU; energinet:DK1; octopus-agile:AGILE-24-10-01:A; "
    "caiso:TH_NP15_GEN-APND; nyiso:N.Y.C. (or pick a region: tt region list).\n"
    "Choose your own zone or tariff; tt never works out a location."
)


def cmd_price(args: argparse.Namespace) -> int:
    # Here, not at the top: their network code is not needed to start tt.
    from ..store.prices import (
        PROVIDERS,
        _mean_rate,
        get_day,
        mirror_base,
        source_parts,
        terms_lines,
    )

    cfg = settings.load().section("energy")
    source = args.source if args.source is not None else cfg.get("price_source", "")
    from_region = None
    if not source and args.source is None and cfg.get("region"):
        # A region with a price zone names the source, as it does for a run's cost.
        from ..store import regions

        try:
            plan = regions.resolve(cfg["region"])
        except ValueError:
            plan = None
        if plan and plan.get("price"):
            source, from_region = plan["price"]["source"], plan["region"]["code"]
    try:
        day = date.fromisoformat(args.date) if args.date else datetime.now(UTC).date()
        if args.date and day.isoformat() != args.date:
            raise ValueError("date must be YYYY-MM-DD")
        if source:
            source_parts(source)
    except ValueError as exc:
        raise ReadError(f"tt price: {exc}") from None
    if not source:
        catalogue = {key: spec["terms"] for key, spec in PROVIDERS.items()}
        print(
            json_document({"source": None, "message": _GUIDANCE, "providers": catalogue})
            if args.json
            else _GUIDANCE
        )
        if not args.json:
            for key, terms in catalogue.items():
                print(key + ": " + " ".join(terms_lines(terms)))
        return 0
    try:
        entry = get_day(source, day, refresh=args.refresh, required=True)
    except ValueError as exc:
        raise ReadError(f"tt price: {exc}.", "error", 1) from None
    values = [r[2] for r in entry["intervals"]]
    # By the time each price held, as an account does: rows are not all one length.
    mean = _mean_rate(entry["intervals"])
    current = next((r[2] for r in entry["intervals"] if r[0] <= time.time() < r[1]), None)
    adder = cfg.get("price_adder_per_kwh")
    provider, zone = source_parts(source)
    payload = {
        **entry,
        "date": day.isoformat(),
        "zone": zone,
        "mean_per_kwh": mean,
        "lowest_per_kwh": min(values),
        "highest_per_kwh": max(values),
        "current_per_kwh": current,
        "currency": entry["intervals"][0][3],
        "adder_per_kwh": adder,
        "cost_price_per_kwh": mean + (adder or 0),
        "current_cost_price_per_kwh": current + (adder or 0) if current is not None else None,
    }
    spec = PROVIDERS[provider]
    payload["terms"] = spec["terms"]
    if spec["terms"]["direct_calls"] == "asks not to" and not mirror_base(source):
        payload["mirror_notice"] = (
            "This source prefers a mirror; set energy.mirror for distributed installations."
        )
    if from_region:
        payload["from_region"] = from_region
    if args.json:
        print(json_document(payload))
        return 0
    unit = f"{payload['currency']}/kWh"
    print(f"{PROVIDERS[provider]['name']}, {zone}, {day} (UTC): {entry['kind']}")
    print(
        f"  mean      {payload['mean_per_kwh']:.4f} {unit}  "
        f"(lowest {min(values):.4f}, highest {max(values):.4f}, {len(values)} intervals)"
    )
    if current is not None:
        print(f"  now       {current:.4f} {unit}")
    if adder is not None:
        print(f"  you add   {adder:.4f} {unit}  (energy.price_adder_per_kwh)")
    print(
        f"  for cost  {payload['cost_price_per_kwh']:.4f} {unit} on average; "
        "a run is priced interval by interval"
    )
    fetched = datetime.fromtimestamp(entry["fetched_at"], UTC).strftime("%Y-%m-%d %H:%M UTC")
    print(
        f"Fetched {fetched}. "
        + (
            "The day is complete and is not fetched again."
            if entry["complete"]
            else "The day is not complete yet; it is asked for again later."
        )
    )
    print(entry["licence"])
    if from_region:
        print(f"The source is the price zone of the region in force ({from_region}).")
    for line in terms_lines(spec["terms"]):
        print(line)
    if payload.get("mirror_notice"):
        print(payload["mirror_notice"])
    return 0


def register(sub: Any) -> None:
    parser = sub.add_parser(
        "price",
        help="the day's electricity price from the source you named, used for cost",
        description=(
            "Show a day's electricity price from the source named in energy.price_source: "
            "its mean, lowest and highest, the price now, what kind of price it is and where "
            "it came from. It is fetched at most once a day and kept; nothing is fetched "
            "unless a source is named."
        ),
        epilog=(
            "examples:\n"
            "  tt config set energy.price_source energinet:DK1\n"
            "  tt price\n"
            "  tt price --source caiso:TH_NP15_GEN-APND --date 2026-11-18"
        ),
    )
    parser.add_argument("--date", metavar="YYYY-MM-DD", help="UTC day (default: today)")
    parser.add_argument("--source", metavar="PROVIDER:ZONE", help="source for this call only")
    parser.add_argument(
        "--refresh", action="store_true", help="fetch again now (unless TT_OFFLINE)"
    )
    parser.add_argument("--json", action="store_true", help="print strict JSON")
    parser.set_defaults(func=cmd_price)
