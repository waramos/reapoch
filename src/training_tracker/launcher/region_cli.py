"""Choose a region and inspect its offline source plan."""

from __future__ import annotations

import argparse
from typing import Any

from .. import settings
from .config_cli import write_setting
from .guard import AGENT_REFUSAL_CODE, require_yes
from .read_cli import ReadError, json_document


def _show(plan: dict[str, Any]) -> str:
    # Here, not at the top: their network code is not needed to start tt.
    from ..store import regions
    from ..store.grid import yearly_mix

    region = plan["region"]
    lines = [" > ".join(n["name"] + " (" + n["code"] + ")" for n in region["path"])]
    price = plan["price"]
    lines.append(
        f"price: {price['source']} ({price['level']}); {price['kind']}"
        if price
        else "price: none; enter your own tariff or energy.price_source"
    )
    for quantity in ("mix", "carbon"):
        entry = plan[quantity]["yearly"]
        lines.append(f"{quantity}: {entry['source']}, year {entry['year']} ({entry['level']})")
        if region["level"] != entry["level"]:
            lines.append(
                f"The {quantity} is for the whole {entry['level']}; "
                f"{region['name']} has no yearly figures of its own."
            )
    live = plan["mix"]["live"]
    if live:
        lines.append(
            f"Live mix available: {live['source']} ({live['level']}); "
            f"energy.live true fetches the daily mix from {live['name']}; "
            f"{live['kind']}; {live['scope']}. A complete day is fetched once; "
            "a partial day after six hours, a failed attempt after an hour. " + live["attribution"]
        )
    mix = yearly_mix(plan["mix"]["yearly"]["from"])
    lines.append("source              share     g CO2e/kWh (life-cycle)")
    for row in mix["sources"]:
        intensity = "unknown" if row["g_co2e_per_kwh"] is None else f"{row['g_co2e_per_kwh']:g}"
        lines.append(f"{row['source']:<19} {row['share']:>7.1%}   {intensity}")
    lines.append(f"Ember, Yearly Electricity Data, {mix['year']}, CC BY 4.0.")
    note = regions.find(region["code"]).get("note")
    if note:
        lines.append(note)
    return "\n".join(lines)


def cmd_region(args: argparse.Namespace) -> int:
    from ..store import regions

    cfg = settings.load().section("energy")
    action = args.region_action
    try:
        if action == "list":
            nodes = regions.search(args.query or "")
            more = 0
            if not args.query:
                nodes = [
                    n
                    for n in nodes
                    if n["level"] == "zone"
                    or n.get("mix")
                    or any(z["code"].startswith(n["code"] + "/") for z in nodes)
                ]
                more = sum(n["level"] == "country" for n in regions.search("")) - sum(
                    n["level"] == "country" for n in nodes
                )
            payload = {"regions": [], "more_countries": more}
            for node in nodes:
                plan = regions.resolve(node["code"])
                payload["regions"].append({**node, "plan": plan})
            if args.json:
                print(json_document(payload))
            else:
                # Columns, so that forty countries and their zones can be read down the page.
                rows = []
                for node in payload["regions"]:
                    plan = node["plan"]
                    indent = "  " if node["level"] == "zone" else ""
                    live = plan["mix"]["live"]
                    rows.append(
                        (
                            indent + node["code"],
                            node["name"],
                            "daily price" if plan["price"] else "-",
                            f"live mix ({live['level']})" if live else "-",
                        )
                    )
                widths = [max(len(row[i]) for row in rows) for i in range(3)] if rows else []
                for row in rows:
                    line = "  ".join(
                        cell.ljust(width) for cell, width in zip(row, widths, strict=False)
                    )
                    print(f"{line}  {row[3]}".rstrip())
                if rows:
                    print("Every region also has its country's yearly mix and carbon intensity.")
                if not args.query:
                    print(
                        f"{more} more countries have yearly figures; "
                        "search with tt region list QUERY."
                    )
            return 0
        code = args.code if action in ("show", "set") else cfg.get("region") or cfg.get("country")
        plan = regions.resolve(code) if code else None
        if action == "set":
            if not require_yes(
                args, "tt region set", "set machine setting energy.region in global settings"
            ):
                return AGENT_REFUSAL_CODE
            write_setting(
                "global",
                settings.global_config_path(),
                "energy.region",
                plan["region"]["code"] if plan else "",
            )
        message = "no region is set; examples: tt region list; tt region set GBR/13"
        payload = {
            "plan": plan,
            "live": bool(cfg.get("live")),
            "message": message if plan is None else None,
        }
        if action == "set" and plan:
            price = cfg.get("price_source") or (plan["price"] or {}).get("source")
            payload["message"] = (
                f"Price source: {price}; a price is fetched once a day from that provider."
                if price
                else "No price is fetched."
            ) + " The mix is the country's yearly one (the world's for WLD)."
        if args.json:
            print(json_document(payload))
        else:
            print(_show(plan) if plan else message)
            if plan and payload["message"]:
                print(payload["message"])
        return 0
    except ValueError as exc:
        raise ReadError(f"tt region: {exc}") from None


def register(sub: Any) -> None:
    parser = sub.add_parser(
        "region",
        help="choose a region and inspect its grid sources",
        epilog="examples:\n  tt region\n  tt region set GBR/13",
    )
    parser.add_argument("--json", action="store_true", help="print strict JSON")
    parser.set_defaults(func=cmd_region, region_action=None)
    children = parser.add_subparsers(dest="region_action")
    for action, example in (("list", "London"), ("show", "GBR/13"), ("set", "GBR/13")):
        p = children.add_parser(
            action, help=f"{action} regions", epilog=f"example:\n  tt region {action} {example}"
        )
        p.add_argument(
            "--json", action="store_true", default=argparse.SUPPRESS, help="print strict JSON"
        )
        if action == "list":
            p.add_argument("query", nargs="?", help="substring of a region code or name")
        else:
            p.add_argument(
                "code", help="region code or exact name; an empty value clears the setting"
            )
        if action == "set":
            p.add_argument(
                "--yes",
                action="store_true",
                help="confirm changing a machine setting in agent mode",
            )
        p.set_defaults(func=cmd_region)
