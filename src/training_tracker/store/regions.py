"""The user-selected grid hierarchy and its source plan. Standard library only."""

from __future__ import annotations

import difflib
import json
import re
from functools import lru_cache
from importlib import resources
from typing import Any

from .energy import CARBON_LICENCE, CARBON_SOURCE, carbon_table
from .grid import yearly_mix
from .prices import PROVIDERS, source_parts


def _keys(value: dict, allowed: set[str], label: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    for key in value:
        if key not in allowed:
            raise ValueError(f"unknown key {label}.{key}")


@lru_cache(maxsize=1)
def load() -> dict[str, dict[str, Any]]:
    """Load and validate the catalogue, with countries supplied by the carbon table."""
    path = resources.files("training_tracker.store").joinpath("data", "regions.json")
    with path.open(encoding="utf-8") as handle:
        extra = json.load(handle)
    _keys(extra, {"schema_version", "countries"}, "catalogue")
    if extra.get("schema_version") != 1:
        raise ValueError("unknown catalogue schema_version")
    if not isinstance(extra.get("countries"), dict):
        raise ValueError("catalogue.countries must be an object")
    nodes = {}
    for row in carbon_table():
        code = row["iso3"]
        nodes[code] = {
            "code": code,
            "name": row["area"],
            "level": "world" if code == "WLD" else "country",
        }
    for code, entry in extra["countries"].items():
        if code not in nodes or code == "WLD":
            raise ValueError(f"unknown country {code}")
        _keys(entry, {"mix", "zones", "note"}, code)
        for key in ("mix", "note"):
            if key in entry and not isinstance(entry[key], str):
                raise ValueError(f"{code}.{key} must be text")
        if not isinstance(entry.get("zones", []), list):
            raise ValueError(f"{code}.zones must be a list")
        nodes[code].update({k: v for k, v in entry.items() if k != "zones"})
        seen = set()
        for zone in entry.get("zones", []):
            _keys(zone, {"code", "name", "price", "mix", "note"}, code)
            z = zone.get("code", "")
            if not isinstance(z, str) or not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,23}", z.upper()):
                raise ValueError(f"invalid zone code {code}/{z}")
            full = f"{code}/{z}"
            if full.upper() in seen:
                raise ValueError(f"duplicate zone {full}")
            seen.add(full.upper())
            if not isinstance(zone.get("name"), str) or not zone["name"]:
                raise ValueError(f"invalid zone name {full}")
            for key in ("price", "mix", "note"):
                if key in zone and not isinstance(zone[key], str):
                    raise ValueError(f"{full}.{key} must be text")
            if "price" in zone:
                source_parts(zone["price"])
            nodes[full] = {**zone, "code": full, "level": "zone"}
    return nodes


def search(query: str) -> list[dict[str, Any]]:
    """Find regions by a substring, ordered from world to countries and their zones."""
    nodes = load()
    ordered = [nodes["WLD"]]
    for node in sorted(
        (n for n in nodes.values() if n["level"] == "country"), key=lambda n: n["name"]
    ):
        ordered.append(node)
        ordered.extend(n for n in nodes.values() if n["code"].startswith(node["code"] + "/"))
    q = query.casefold()
    return [dict(n) for n in ordered if q in n["code"].casefold() or q in n["name"].casefold()]


def find(text: str) -> dict[str, Any]:
    """Find a code or exact English name, offering close matches on failure."""
    q = text.strip().casefold()
    nodes = search("")
    for node in nodes:
        if q in (node["code"].casefold(), node["name"].casefold()):
            return node
    matches = search(text.strip()) if q else []
    ranked = sorted(
        nodes,
        key=lambda n: (
            -max(
                difflib.SequenceMatcher(None, q, n[k].casefold()).ratio() for k in ("code", "name")
            )
        ),
    )
    for node in ranked:
        if node not in matches:
            matches.append(node)
    suggestions = ", ".join(f"{n['code']} ({n['name']})" for n in matches[:5])
    raise ValueError(f"unknown region {text!r}; close matches: {suggestions}")


def resolve(code: str) -> dict[str, Any]:
    """Describe the finest available source for each quantity without fetching anything."""
    node = find(code)
    nodes = load()
    path = [nodes["WLD"]]
    if node["level"] != "world":
        path.append(nodes[node["code"].split("/")[0]])
    if node["level"] == "zone":
        path.append(node)
    path = [{k: n[k] for k in ("code", "name", "level")} for n in path]
    country = path[1]["code"] if len(path) > 1 else "WLD"
    mix = yearly_mix(country) or yearly_mix("WLD")
    mix_level = "world" if mix["iso3"] == "WLD" else "country"
    table = {r["iso3"]: r for r in carbon_table()}
    carbon = table.get(country) or table["WLD"]
    live = None
    price = None
    for item in reversed(path):
        entry = nodes[item["code"]]
        if live is None and entry.get("mix"):
            from .grid import PROVIDERS as MIX_PROVIDERS
            from .grid import source_parts as mix_parts

            spec = MIX_PROVIDERS[mix_parts(entry["mix"])[0]]
            live = {
                "source": entry["mix"],
                "level": item["level"],
                "from": item["code"],
                **{k: spec[k] for k in ("kind", "basis", "scope", "attribution", "name")},
            }
            if entry["mix"].startswith(("caiso:", "nyiso:")):
                live["level"] = "grid operator area"
        if item["level"] == "zone" and entry.get("price"):
            provider, _ = source_parts(entry["price"])
            price = {
                "source": entry["price"],
                "level": "zone",
                "from": item["code"],
                "kind": PROVIDERS[provider]["kind"],
            }
    return {
        "region": {**path[-1], "path": path},
        "price": price,
        "mix": {
            "yearly": {
                "source": "ember:" + mix["iso3"],
                "level": mix_level,
                "from": mix["iso3"],
                "year": mix["year"],
            },
            "live": live,
        },
        "carbon": {
            "yearly": {
                "source": "ember:" + carbon["iso3"],
                "level": "world" if carbon["iso3"] == "WLD" else "country",
                "year": carbon["year"],
                "g_co2e_per_kwh": carbon["g_co2e_per_kwh"],
            }
        },
    }


def levels(plan: dict[str, Any]) -> dict[str, str | None]:
    """What exists for a region and at which level, as sentences for a page to show.

    One place for the wording, so that a list, a map and a command do not each say it
    their own way.
    """
    from .prices import PROVIDERS, source_parts

    region = plan["region"]
    price, mix, carbon = plan["price"], plan["mix"], plan["carbon"]["yearly"]
    yearly = mix["yearly"]
    area = find(yearly["from"])["name"]
    coarser = yearly["from"] != region["code"]
    if price:
        provider = PROVIDERS[source_parts(price["source"])[0]]["name"]
        price_text = f"A daily price for this zone from {provider}: {price['kind']}."
    else:
        price_text = (
            "None for this region. Enter your own tariff (energy.price_per_kwh) or name a "
            "source (energy.price_source)."
        )
    mix_text = f"Yearly, for {area} ({yearly['year']})"
    if coarser:
        mix_text += f": {region['name']} has no yearly figures of its own"
    mix_text += "."
    carbon_text = (
        f"Yearly average for {area} ({carbon['year']}): {carbon['g_co2e_per_kwh']:.0f} g "
        "CO2e/kWh, life-cycle."
    )
    live = mix["live"]
    live_text = None
    if live:
        where = "this zone" if live["level"] == "zone" else f"the {live['level']}"
        live_text = (
            f"With live data on, the mix of the hours a run spanned comes from {live['name']}, "
            f"for {where}: {live['kind']}; {live['scope']} emissions. One request a day. "
            f"{live['attribution']}."
        )
    return {"price": price_text, "mix": mix_text, "carbon": carbon_text, "live": live_text}


def provenance(plan: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Build attribution beside each planned quantity, including unused live sources."""
    result = {}
    for quantity, dataset in (("mix", "generation_mix.csv"), ("carbon", "carbon_intensity.csv")):
        yearly = plan[quantity]["yearly"]
        area = find(yearly["source"].split(":", 1)[1])["name"]
        result[quantity] = [
            {
                "what": "generation mix and emissions by source"
                if quantity == "mix"
                else "carbon intensity",
                "provider": CARBON_SOURCE,
                "dataset": dataset + " (bundled)",
                "year": yearly["year"],
                "licence": CARBON_LICENCE,
                "retrieved": "bundled with the tool",
                "level": yearly["level"],
                "area": area,
            }
        ]
    for quantity, entry in (("price", plan["price"]), ("mix", plan["mix"]["live"])):
        if entry:
            provider = entry["source"].split(":", 1)[0]
            result.setdefault(quantity, []).append(
                {
                    "what": quantity + " source plan (not fetched)",
                    "provider": PROVIDERS[provider]["name"]
                    if provider in PROVIDERS
                    else "NESO Carbon Intensity API",
                    "endpoint": entry["source"],
                    "licence": "not retrieved",
                    **(
                        {"terms": dict(PROVIDERS[provider]["terms"])} if quantity == "price" else {}
                    ),
                    "level": entry["level"],
                }
            )
    return result


def snapshot(cfg: dict[str, Any], created_at: float) -> dict[str, Any] | None:
    """Record settings and source provenance once at run creation."""
    code = cfg.get("region") or cfg.get("country")
    if not code:
        return None
    plan = resolve(code)
    sources = provenance(plan)
    for quantity, entries in sources.items():
        if plan[quantity] is not None:
            plan[quantity]["provenance"] = entries
    return {
        "schema_version": 2,
        "created_at": created_at,
        **plan,
        "settings": {
            k: cfg.get(k) for k in ("region", "country", "price_source", "live", "g_co2e_per_kwh")
        },
    }
