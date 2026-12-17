"""Yearly and opt-in live generation with attributed emissions. Standard library only."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import time
from bisect import bisect_left, bisect_right
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from importlib import resources
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

from ..paths import grid_dir
from . import _daycache
from .prices import _eastern_offset, _number, _timestamp

SOURCES = {
    "Bioenergy": "renewable",
    "Coal": "fossil",
    "Gas": "fossil",
    "Hydro": "renewable",
    "Nuclear": "nuclear",
    "Other fossil": "fossil",
    "Other renewables": "renewable",
    "Solar": "renewable",
    "Wind": "renewable",
}


@lru_cache(maxsize=1)
def _table() -> dict[str, Any]:
    areas: dict[str, Any] = {}
    path = resources.files("training_tracker.store").joinpath("data", "generation_mix.csv")
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            mix = areas.setdefault(
                row["iso3"],
                {"area": row["area"], "iso3": row["iso3"], "year": int(row["year"]), "sources": []},
            )
            mix["sources"].append(
                {
                    "source": row["source"],
                    "share": float(row["share_percent"]),
                    "g_co2e_per_kwh": float(row["g_co2e_per_kwh"])
                    if row["g_co2e_per_kwh"]
                    else None,
                }
            )
    for mix in areas.values():
        rows = sorted(mix["sources"], key=lambda row: -row["share"])
        total = sum(row["share"] for row in rows)
        for row in rows:
            row["share"] /= total
        # Keep absent sources at zero: a rounding residual must not invent generation.
        last = max(i for i, row in enumerate(rows) if row["share"] > 0)
        rows[last]["share"] = 1 - sum(row["share"] for row in rows[:last])
        mix["sources"] = rows
    return areas


def yearly_mix(iso3: str) -> dict[str, Any] | None:
    """Return an area's yearly mix with normalised generation shares."""
    import copy

    return copy.deepcopy(_table().get(iso3.upper()))


def breakdown(kwh: float | None, mix: dict[str, Any]) -> dict[str, Any]:
    """Allocate energy and emissions using each source's own life-cycle intensity."""
    rows = []
    missing = []
    for row in mix["sources"]:
        energy = kwh * row["share"] if kwh is not None else None
        intensity = row["g_co2e_per_kwh"]
        if intensity is None and row["share"] > 0:
            missing.append(row["source"])
        rows.append(
            {
                "source": row["source"],
                "share": row["share"],
                "kwh": energy,
                "g_co2e": energy * intensity
                if energy is not None and intensity is not None
                else None,
            }
        )
    intensity = (
        None
        if missing
        else sum(row["share"] * (row["g_co2e_per_kwh"] or 0) for row in mix["sources"])
    )
    result = {
        "by_source": rows,
        "g_co2e": kwh * intensity if kwh is not None and intensity is not None else None,
        "g_co2e_per_kwh": intensity,
    }
    if missing:
        result["reason"] = "Missing source intensity: " + ", ".join(missing)
    elif kwh is None:
        result["reason"] = "Energy was not measured."
    return result


def account(
    plan: dict[str, Any],
    kwh: float | None,
    settings_from: str,
    live: bool,
    entered: float | None,
    pieces: list | None = None,
) -> dict[str, Any]:
    """Account for live intervals with a yearly fallback and a separate entered total."""
    from .regions import provenance

    yearly = plan["mix"]["yearly"]
    mix = yearly_mix(yearly["from"])
    parts = breakdown(kwh, mix)
    shares = {
        kind: sum(row["share"] for row in mix["sources"] if SOURCES[row["source"]] == kind)
        for kind in ("fossil", "renewable", "nuclear")
    }
    available = plan["mix"]["live"]
    emissions = {k: v for k, v in parts.items() if k != "by_source"}
    emissions.update(
        {
            "method": "yearly mix of the country, each source at its own life-cycle intensity"
            if yearly["level"] == "country"
            else "yearly mix of the world, each source at its own life-cycle intensity",
            "scope": "life-cycle",
            "level": yearly["level"],
        }
    )
    result = {
        "region": plan["region"],
        "settings_from": settings_from,
        "mix": {
            "level": yearly["level"],
            "from": yearly["from"],
            "period": f"year {yearly['year']}",
            "status": "yearly",
            "source": yearly["source"],
            "provider": "Ember, Yearly Electricity Data",
            "licence": "CC BY 4.0",
        },
        "by_source": parts["by_source"],
        "shares": shares,
        "emissions": emissions,
        "live": {
            "available": {k: available[k] for k in ("source", "level")} if available else None,
            "enabled": bool(live and available),
            "note": "Live mix is off; set energy.live true or use --live for this call."
            if available
            else "The generation mix is the bundled yearly one.",
        },
        "provenance": provenance(plan)["mix"][:1],
    }

    result = _live_account(result, plan, pieces or [], kwh)
    if entered is not None:
        emissions = dict(emissions)
        emissions.update(
            {
                "g_co2e": kwh * entered if kwh is not None else None,
                "g_co2e_per_kwh": entered,
                "method": "total intensity entered by the user; not the sum of the sources",
                "level": "entered",
            }
        )
        emissions.pop("reason", None)
        result["emissions"] = emissions
    return result


def _grams(value: float | None) -> str:
    return "unknown emissions" if value is None else f"{value:.3g} g CO2e"


def _sources(rows: list[dict[str, Any]], *, amounts: bool) -> str:
    """The sources in order of share, with the run's energy and grams when they are wanted."""
    parts = []
    for row in rows:
        text = f"{row['source']} {row['share']:.1%}"
        if amounts and row.get("kwh") is not None:
            detail = f"{row['kwh'] * 1000:.3g} Wh"
            if row.get("g_co2e") is not None:
                detail += f", {row['g_co2e']:.3g} g"
            text += f" ({detail})"
        parts.append(text)
    return ", ".join(parts)


def describe(grid: dict[str, Any], *, brief: bool = False) -> str:
    """Say in sentences where a run's electricity came from, at which level, and from whom."""
    from .regions import find

    region = grid["region"]
    mix = grid["mix"]
    if mix["status"] != "yearly":
        return _describe_live(grid, brief=brief)
    area = find(mix["from"])["name"]
    year = str(mix["period"]).removeprefix("year ")
    what = f"the yearly mix of {area}, {year}"
    if mix["from"] != region["code"]:
        what += f" ({region['name']} has no yearly figures of its own)"
    if brief:
        return f"Region: {region['name']} ({region['code']}); {what}\n" + _sources(
            grid["by_source"][:3], amounts=False
        )
    emissions = grid["emissions"]
    lines = [
        f"Where the electricity came from: {region['name']} ({region['code']}); {what}.",
        "  " + _sources(grid["by_source"], amounts=True) + ".",
        "  " + ", ".join(f"{name} {share:.1%}" for name, share in grid["shares"].items()) + ".",
    ]
    if emissions.get("g_co2e_per_kwh") is not None:
        lines.append(
            f"  Emissions: {_grams(emissions.get('g_co2e'))} "
            f"({emissions['g_co2e_per_kwh']:.0f} g/kWh); {emissions['method']}."
        )
    else:
        lines.append(f"  Emissions: {emissions['method']}.")
    if grid["live"].get("note"):
        lines.append("  " + grid["live"]["note"])
    lines.append(f"  {mix['provider']}, {year}, {mix['licence']}.")
    return "\n".join(lines)


def _kinds(emissions: dict[str, Any]) -> str:
    """How many intervals were measured, forecast and estimated, leaving out the absent."""
    counts = emissions.get("intervals", {})
    words = (("actual", "measured"), ("forecast", "forecast"), ("estimated", "estimated"))
    return ", ".join(f"{counts[kind]} {word}" for kind, word in words if counts.get(kind))


def sentence(grid: dict[str, Any]) -> str:
    """One or two sentences that say what the mix is: for a page that draws the rest."""
    from .regions import find

    region, mix = grid["region"], grid["mix"]
    if mix["status"] == "yearly":
        area = find(mix["from"])["name"]
        text = f"The yearly mix of {area} ({str(mix['period']).removeprefix('year ')})"
        if mix["from"] != region["code"]:
            text += f": {region['name']} has no yearly figures of its own"
        return text + "."
    emissions = grid["emissions"]
    kinds = _kinds(emissions)
    text = (
        f"Live mix from {mix['provider']} for {', '.join(mix['period'])}, at the level of the "
        f"{mix['level']}; {mix['live_fraction']:.0%} of this run's energy fell in a published "
        "interval"
    )
    text += "." if mix["live_fraction"] >= 0.9995 else ", and the rest uses the yearly mix."
    text += (
        f" The intensity is {emissions['method']} ({emissions['scope']}; "
        f"{emissions.get('basis', mix['basis'])})"
    )
    return text + (f"; intervals: {kinds}." if kinds else ".")


def describe_runs(accounts: list[tuple[str, dict[str, Any] | None]]) -> list[str]:
    """Group equal grid accounts, naming the runs when more than one differs."""
    grouped: dict[str, tuple[dict, list[str]]] = {}
    for run_id, grid in accounts:
        if grid:
            key = json.dumps(grid, sort_keys=True)
            grouped.setdefault(key, (grid, []))[1].append(run_id)
    return [
        (f"{', '.join(ids)}:\n" if len(grouped) > 1 else "") + describe(grid)
        for grid, ids in grouped.values()
    ]


# Live rows are [UTC start, UTC end, normalised shares, reported intensity, kind].

ESTIMATED = "estimated from the live mix with the yearly life-cycle intensity of each source"


def _normalise(values: dict[str, float]) -> dict[str, float]:
    total = sum(values.values())
    return {k: v / total for k, v in values.items()} if total > 0 else {}


def _reported(record: dict) -> tuple[float | None, str | None]:
    intensity = record.get("intensity", {})
    for kind in ("actual", "forecast"):
        value = intensity.get(kind)
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            return max(0, _number(value)), kind
    return None, None


def _neso(bodies: list[tuple[date, str, bytes]]) -> tuple[list, dict]:
    fuels = dict(
        zip(
            ("biomass", "coal", "gas", "hydro", "nuclear", "solar", "wind", "imports", "other"),
            ("Bioenergy", "Coal", "Gas", "Hydro", "Nuclear", "Solar", "Wind", "Imports", "Other"),
            strict=True,
        )
    )
    rows, intensities = [], {}
    for _, kind, body in bodies:
        data = json.loads(body)["data"]
        if isinstance(data, dict):
            data = data["data"]
        elif data and "data" in data[0]:
            data = data[0]["data"]
        for record in data:
            start, end = _timestamp(record["from"]), _timestamp(record["to"])
            reported, label = _reported(record)
            if kind == "intensity":
                intensities[(start, end)] = (reported, label)
                continue
            values = {}
            for fuel in record["generationmix"]:
                name = fuels.get(fuel["fuel"], "Other")
                values[name] = values.get(name, 0) + max(0, _number(fuel["perc"]))
            shares = _normalise(values)
            if shares:
                rows.append([start, end, shares, reported, label])
    for row in rows:
        if (row[0], row[1]) in intensities:
            row[3], row[4] = intensities[(row[0], row[1])]
    return rows, {}


def _charts_source(name: str) -> str | None:
    name = name.lower()
    if any(
        s in name
        for s in ("consumption", "load", "share", "trading", "import", "export", "forecast")
    ):
        return None
    # A battery gives back what it took: like pumped hydro, it is storage and not a source.
    if "battery" in name:
        return None
    for word, source in (("nuclear", "Nuclear"), ("solar", "Solar"), ("wind", "Wind")):
        if word in name:
            return source
    if "hydro" in name:
        return None if "pumped" in name else "Hydro"
    if "biomass" in name:
        return "Bioenergy"
    # Some countries report "Other renewables" as one series (seen for Norway).
    if "geothermal" in name or "renewable" in name:
        return "Other renewables"
    if ("coal" in name or "lignite" in name) and "gas" not in name:
        return "Coal"
    if "gas" in name:
        return "Gas"
    # Peat (Ireland, Finland) and oil shale (Estonia) have no row of their own in the yearly
    # table: they are counted with the other fossil fuels, whose yearly intensity is lower
    # than theirs, so an estimate for those countries errs low.
    if "oil" in name or "waste" in name or "peat" in name:
        return "Other fossil"
    return "Other"


def _charts(bodies: list[tuple[date, str, bytes]]) -> tuple[list, dict]:
    rows, unknown = [], set()
    data = json.loads(bodies[0][2])
    stamps = [_number(t) for t in data["unix_seconds"]]
    if len(stamps) < 2 or any(b <= a for a, b in zip(stamps, stamps[1:], strict=False)):
        raise ValueError("invalid generation timestamps")
    series = []
    for record in data["production_types"]:
        source = _charts_source(record["name"])
        if source is None:
            continue
        if source == "Other":
            unknown.add(record["name"])
        if len(record["data"]) != len(stamps):
            raise ValueError("incomplete generation arrays")
        series.append((source, record["data"]))
    # A stamp the source left out leaves that time without a mix, and the day
    # incomplete; a change of step within the day keeps each row its own length.
    lengths = _daycache.row_seconds(stamps)
    for i, start in enumerate(stamps):
        end = start + lengths[i]
        values = {}
        for source, values_by_time in series:
            value = values_by_time[i]
            if value is not None:
                values[source] = values.get(source, 0) + max(0, _number(value))
        shares = _normalise(values)
        if shares:
            rows.append([start, end, shares, None, None])
    return rows, {
        "other_names": sorted(unknown),
        "licence": str(data.get("license_info", "CC BY 4.0")),
    }


def _csv(body: bytes, column: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(body.decode("utf-8-sig")))
    if column not in (reader.fieldnames or []):
        return []
    return list(reader)


def _pacific_rows(day: date, body: bytes) -> list[tuple[float, dict]]:
    seen = set()
    rows = []
    for record in _csv(body, "Time"):
        local = datetime.combine(day, datetime.strptime(record["Time"], "%H:%M").time())
        # Pacific follows the same US clock-change dates as Eastern, three hours behind.
        offset = _eastern_offset(local, repeated=local in seen) - 3
        seen.add(local)
        rows.append(((local.replace(tzinfo=UTC) - timedelta(hours=offset)).timestamp(), record))
    return rows


def _caiso(bodies: list[tuple[date, str, bytes]]) -> tuple[list, dict]:
    fuels = {
        "Solar": "Solar",
        "Wind": "Wind",
        "Geothermal": "Other renewables",
        "Biomass": "Bioenergy",
        "Biogas": "Bioenergy",
        "Small hydro": "Hydro",
        "Large Hydro": "Hydro",
        "Coal": "Coal",
        "Nuclear": "Nuclear",
        "Natural Gas": "Gas",
        "Imports": "Imports",
        "Other": "Other",
    }
    carbon = {}
    rows = []
    for day, kind, body in bodies:
        if kind == "co2":
            for stamp, record in _pacific_rows(day, body):
                carbon[stamp] = {}
                for name, value in record.items():
                    if name != "Time" and value:
                        source = fuels.get(name.removesuffix(" CO2"), "Other")
                        carbon[stamp][source] = carbon[stamp].get(source, 0) + max(
                            0, _number(value)
                        )
    for day, kind, body in bodies:
        if kind != "fuel":
            continue
        for stamp, record in _pacific_rows(day, body):
            values = {}
            for name, source in fuels.items():
                if record.get(name):
                    values[source] = values.get(source, 0) + max(0, _number(record[name]))
            total = sum(values.values())
            if total:
                rows.append(
                    [
                        stamp,
                        stamp + 300,
                        _normalise(values),
                        sum(carbon[stamp].values()) * 1000 / total if stamp in carbon else None,
                        "actual" if stamp in carbon else None,
                        {
                            name: carbon[stamp].get(name, 0) * 1000 / value if value else 0
                            for name, value in values.items()
                        }
                        if stamp in carbon
                        else None,
                    ]
                )
    return rows, {}


def _nyiso(bodies: list[tuple[date, str, bytes]]) -> tuple[list, dict]:
    fuels = {
        "Dual Fuel": "Gas",
        "Natural Gas": "Gas",
        "Nuclear": "Nuclear",
        "Other Fossil Fuels": "Other fossil",
        "Other Renewables": "Other renewables",
        "Wind": "Wind",
        "Hydro": "Hydro",
    }
    grouped = {}
    for _, _, body in bodies:
        for record in _csv(body, "Time Stamp"):
            local = datetime.strptime(record["Time Stamp"], "%m/%d/%Y %H:%M:%S")
            zone = record["Time Zone"]
            if zone not in ("EST", "EDT"):
                raise ValueError("unknown NYISO time zone")
            end = (
                local.replace(tzinfo=UTC) + timedelta(hours=5 if zone == "EST" else 4)
            ).timestamp()
            source = fuels.get(record["Fuel Category"], "Other")
            values = grouped.setdefault(end, {})
            values[source] = values.get(source, 0) + max(0, _number(record["Gen MW"]))
    rows = []
    earlier = None
    for end in sorted(grouped):
        # A row stands for the five minutes before its stamp, or for less when the one
        # before it came later than that.
        start = end - 300 if earlier is None else max(earlier, end - 300)
        earlier = end
        values = grouped[end]
        if not sum(values.values()):
            continue
        shares = _normalise(values)
        # Divided at UTC midnight, so each day is given its own part.
        midnight = end - end % 86400
        if start < midnight < end:
            rows.append([start, midnight, dict(shares), None, None])
            start = midnight
        rows.append([start, end, shares, None, None])
    return rows, {
        "note": (
            "Dual Fuel is counted as Gas; NYISO does not say whether "
            "these plants burned gas or oil."
        )
    }


def _neso_urls(zone: str, day: date) -> list[tuple[date, str, str]]:
    base = "https://api.carbonintensity.org.uk/"
    span = f"{day}T00:00Z/{day + timedelta(days=1)}T00:00Z"
    if zone == "18":
        return [
            (day, "fuel", base + "generation/" + span),
            (day, "intensity", base + "intensity/date/" + str(day)),
        ]
    return [(day, "fuel", base + "regional/intensity/" + span + "/regionid/" + zone)]


def _charts_urls(zone: str, day: date) -> list[tuple[date, str, str]]:
    return [
        (
            day,
            "fuel",
            "https://api.energy-charts.info/public_power?"
            + urlencode({"country": zone, "start": str(day), "end": str(day + timedelta(days=1))}),
        )
    ]


def _caiso_urls(zone: str, day: date) -> list[tuple[date, str, str]]:
    now = datetime.fromtimestamp(time.time(), UTC).replace(tzinfo=None)
    # Determine today's Pacific date without depending on an installed timezone database.
    local = now - timedelta(hours=8)
    local = now + timedelta(hours=_eastern_offset(local) - 3)
    return [
        (
            d,
            kind,
            "https://www.caiso.com/outlook/"
            + ("current/" if d == local.date() else "history/" + d.strftime("%Y%m%d") + "/")
            + file,
        )
        for d in (day - timedelta(days=1), day)
        for kind, file in (("fuel", "fuelsource.csv"), ("co2", "co2.csv"))
    ]


def _nyiso_urls(zone: str, day: date) -> list[tuple[date, str, str]]:
    return [
        (
            d,
            "fuel",
            "https://mis.nyiso.com/public/csv/rtfuelmix/" + d.strftime("%Y%m%d") + "rtfuelmix.csv",
        )
        for d in (day - timedelta(days=1), day)
    ]


PROVIDERS = {
    "neso": {
        "name": "NESO Carbon Intensity API",
        "pattern": r"(?:[1-9]|1[0-8])",
        "urls": _neso_urls,
        "parser": _neso,
        "basis": "consumption, modelled by the provider",
        "scope": "operational",
        "kind": "provider's estimate of electricity consumed",
        "attribution": "Source: NESO Carbon Intensity API, CC BY 4.0",
    },
    "energy-charts": {
        "name": "Fraunhofer ISE Energy-Charts",
        "pattern": (
            r"(?:at|ba|be|bg|ch|cy|cz|de|dk|ee|es|fi|fr|ge|gr|hr|hu|ie|it|lt|lu|lv|md|me|mk|"
            r"nl|no|pl|pt|ro|rs|se|si|sk|ua|uk|xk)"
        ),
        "urls": _charts_urls,
        "parser": _charts,
        "basis": "production, measured; imports excluded",
        "scope": "life-cycle",
        "kind": "measured generation; intensity estimated from yearly source factors",
        "attribution": "Source: Energy-Charts.info",
    },
    "caiso": {
        "name": "California ISO, Today's Outlook",
        "pattern": r"",
        "urls": _caiso_urls,
        "parser": _caiso,
        "basis": "electricity serving load, imports included",
        "scope": "operational",
        "kind": "operator's figures for electricity serving its load",
        "attribution": "Source: California ISO, Today's Outlook",
    },
    "nyiso": {
        "name": "NYISO",
        "pattern": r"",
        "urls": _nyiso_urls,
        "parser": _nyiso,
        "basis": "production, measured; imports excluded",
        "scope": "life-cycle",
        "kind": "measured generation; intensity estimated from yearly source factors",
        "attribution": "Source: NYISO",
    },
}


def source_parts(source: str) -> tuple[str, str]:
    """Validate a live source before putting any part in an address."""
    provider, colon, zone = source.partition(":")
    if (
        not colon
        or provider not in PROVIDERS
        or not re.fullmatch(PROVIDERS[provider]["pattern"], zone)
    ):
        raise ValueError("unknown provider or malformed zone; providers: " + ", ".join(PROVIDERS))
    return provider, zone


def fetch_day(source: str, day: date) -> dict[str, Any]:
    """Fetch and validate one UTC day's generation intervals."""
    provider, zone = source_parts(source)
    spec = PROVIDERS[provider]
    bodies, addresses = [], []
    for local_day, kind, url in spec["urls"](zone, day):
        addresses.append(urlsplit(url)._replace(query="").geturl())
        try:
            bodies.append((local_day, kind, _daycache.request(url, opener=urlopen, label="grid")))
        except HTTPError as exc:
            if exc.code != 404:
                raise
    rows, extra = spec["parser"](bodies) if bodies else ([], {})
    start = datetime.combine(day, datetime.min.time(), UTC).timestamp()
    end = start + 86400
    intervals = sorted((r for r in rows if start <= r[0] < end), key=lambda r: r[0])
    cursor, covered = start, 0
    for row in intervals:
        a, b, shares, reported = row[:4]
        if not all(math.isfinite(v) for v in (a, b)) or b <= a or a < cursor or b > end:
            raise ValueError("invalid or overlapping generation intervals")
        if not shares or any(
            k not in {*SOURCES, "Imports", "Other"} or not math.isfinite(v) or v < 0
            for k, v in shares.items()
        ):
            raise ValueError("invalid generation shares")
        if reported is not None and (not math.isfinite(reported) or reported < 0):
            raise ValueError("invalid reported intensity")
        covered += b - a
        cursor = b
    if not intervals:
        raise ValueError(f"{spec['name']} has no grid data for {day} (not published, or not kept)")
    return {
        "intervals": intervals,
        "source": source,
        "provider": spec["name"],
        "basis": spec["basis"],
        "scope": spec["scope"],
        "kind": spec["kind"],
        "attribution": spec["attribution"],
        "licence": "CC BY 4.0" if provider in ("neso", "energy-charts") else "not stated",
        "addresses": list(dict.fromkeys(addresses)),
        "fetched_at": time.time(),
        "complete": covered == 86400,
        **extra,
    }


def get_day(
    source: str,
    day: date,
    *,
    refresh: bool = False,
    required: bool = False,
    cache_only: bool = False,
) -> dict[str, Any] | None:
    """Read or fetch a daily mix, sharing price retry and request limits."""
    provider, _ = source_parts(source)
    shared = dict(
        directory=grid_dir,
        providers=PROVIDERS,
        validate=source_parts,
        fetch=fetch_day,
        label="grid",
    )
    entry = _daycache.get_day(source, day, cache_only=True, **shared)
    if entry and entry.get("complete"):
        return entry
    return _daycache.get_day(
        source, day, refresh=refresh, required=required, cache_only=cache_only, **shared
    )


def interval_intensity(row: list, plan: dict) -> dict:
    """Keep reported operational figures distinct from estimated life-cycle figures."""
    spec = PROVIDERS[source_parts(plan["mix"]["live"]["source"])[0]]
    if row[3] is not None:
        return {
            "g_co2e_per_kwh": row[3],
            "method": "reported by the provider",
            "scope": spec["scope"],
            "basis": spec["basis"],
            "kind": row[4],
            "by_source": row[5] if len(row) > 5 else None,
        }
    country = yearly_mix(plan["mix"]["yearly"]["from"])
    world = {r["source"]: r["g_co2e_per_kwh"] for r in yearly_mix("WLD")["sources"]}
    factors = {r["source"]: r["g_co2e_per_kwh"] for r in country["sources"]}
    overall = plan["carbon"]["yearly"]["g_co2e_per_kwh"]
    factors = {
        name: overall
        if name in ("Imports", "Other")
        else (factors.get(name) if factors.get(name) is not None else world.get(name))
        for name in row[2]
    }
    intensity = sum(share * factors[name] for name, share in row[2].items())
    return {
        "g_co2e_per_kwh": intensity,
        "method": ESTIMATED,
        "scope": "life-cycle",
        "basis": spec["basis"],
        "kind": "estimated",
        "by_source": factors,
    }


def day_provenance(entry: dict, day: str) -> dict:
    """Describe the request without exposing its query string."""
    return {
        k: entry.get(k) for k in ("provider", "fetched_at", "attribution", "complete", "cached")
    } | {"day": day, "addresses": entry.get("addresses", [])}


def cached_start(plan: dict, stamp: float) -> dict | None:
    """Read an already cached current interval without making a request."""
    live = plan["mix"]["live"]
    if not live:
        return None
    day = datetime.fromtimestamp(stamp, UTC).date()
    entry = get_day(live["source"], day, cache_only=True)
    row = next((r for r in (entry or {}).get("intervals", []) if r[0] <= stamp < r[1]), None)
    return (
        {
            "interval": row,
            "shares": row[2],
            "intensity": interval_intensity(row, plan),
            "provenance": day_provenance(entry, str(day)),
        }
        if row
        else None
    )


def _live_account(result: dict, plan: dict, pieces: list, kwh: float | None) -> dict:
    import copy

    yearly = copy.deepcopy(
        {k: result[k] for k in ("mix", "by_source", "shares", "emissions", "provenance")}
    )
    result["yearly"] = yearly
    live = plan["mix"]["live"]
    if not result["live"]["enabled"] or not live or not kwh or not pieces:
        wanted = result["live"]["enabled"]
        result["live"]["enabled"] = False
        if wanted and not pieces:
            result["live"]["note"] = "No measured power stretches; the bundled yearly mix is used."
        return result
    days = {}
    for a, b, _, _ in pieces:
        day = datetime.fromtimestamp(a, UTC).date()
        while datetime.combine(day, datetime.min.time(), UTC).timestamp() < b:
            key = str(day)
            if key not in days:
                days[key] = get_day(live["source"], day)
            day += timedelta(days=1)
    intervals = [r for entry in days.values() if entry for r in entry["intervals"]]
    intervals.sort(key=lambda r: r[0])
    # `fetch_day` takes a day's intervals only when they are sorted and apart, so the one
    # that holds a moment is found by bisection, and so are the boundaries in a stretch.
    starts = [r[0] for r in intervals]
    bounds = sorted({t for r in intervals for t in r[:2]})
    infos: dict[int, dict] = {}
    energies, emissions_by_source = {}, {}
    unknown = set()
    live_kwh, grams = 0.0, 0.0
    kinds = {"actual": set(), "forecast": set(), "estimated": set()}
    scopes, bases, methods = set(), set(), set()
    fallback = 0.0
    yearly_rows = {r["source"]: r for r in yearly["by_source"]}
    yearly_intensity = breakdown(1, yearly_mix(plan["mix"]["yearly"]["from"]))["g_co2e_per_kwh"]
    yearly_shares = {name: r["share"] for name, r in yearly_rows.items()}
    yearly_factors = {
        r["source"]: r["g_co2e_per_kwh"]
        for r in yearly_mix(plan["mix"]["yearly"]["from"])["sources"]
    }
    for a, b, p0, p1 in pieces:
        cuts = sorted({a, b, *bounds[bisect_right(bounds, a) : bisect_left(bounds, b)]})
        for start, end in zip(cuts, cuts[1:], strict=False):
            w0 = p0 + (p1 - p0) * (start - a) / (b - a)
            w1 = p0 + (p1 - p0) * (end - a) / (b - a)
            amount = (w0 + w1) * (end - start) / 2 / 3_600_000
            index = bisect_right(starts, start) - 1
            row = intervals[index] if index >= 0 and start < intervals[index][1] else None
            if row:
                info = infos.get(index)
                if info is None:
                    info = infos[index] = interval_intensity(row, plan)
                shares = row[2]
                live_kwh += amount
                kinds[info["kind"] or "estimated"].add(row[0])
                scopes.add(info["scope"])
                bases.add(info["basis"])
                methods.add(info["method"])
                intensity = info["g_co2e_per_kwh"]
                factors = info["by_source"]
            else:
                fallback += amount
                shares, factors, intensity = yearly_shares, yearly_factors, yearly_intensity
            grams += amount * intensity
            for name, share in shares.items():
                energy = amount * share
                energies[name] = energies.get(name, 0) + energy
                if factors is None or factors.get(name) is None:
                    unknown.add(name)
                else:
                    emissions_by_source[name] = (
                        emissions_by_source.get(name, 0) + energy * factors[name]
                    )
    if not live_kwh:
        result["live"].update(
            enabled=False,
            note="No live intervals are cached or available; the bundled yearly mix is used.",
        )
        return result
    if fallback:
        scopes.add("life-cycle")
        bases.add("yearly production for uncovered energy")
        methods.add("yearly source factors for uncovered energy")
    result["mix"].update(
        {
            **{k: live[k] for k in ("level", "from", "source")},
            "provider": PROVIDERS[source_parts(live["source"])[0]]["name"],
            "basis": "; ".join(sorted(bases)),
            "period": sorted(days),
            "status": "live and yearly" if fallback else "live",
            "live_fraction": min(1, live_kwh / kwh),
        }
    )
    result["by_source"] = [
        {
            "source": name,
            "kwh": amount,
            "share": amount / kwh,
            "g_co2e": None if name in unknown else emissions_by_source.get(name, 0),
        }
        for name, amount in sorted(energies.items(), key=lambda pair: -pair[1])
    ]
    result["shares"] = {
        kind: sum(r["share"] for r in result["by_source"] if SOURCES.get(r["source"]) == kind)
        for kind in ("fossil", "renewable", "nuclear")
    }
    result["emissions"] = {
        "g_co2e": grams,
        "g_co2e_per_kwh": grams / kwh,
        "method": "; ".join(sorted(methods)),
        "scope": " + ".join(sorted(scopes)),
        "basis": "; ".join(sorted(bases)),
        "level": live["level"],
        "intervals": {k: len(v) for k, v in kinds.items()},
        "source_emissions": "Unknown by source where the provider reports only a total intensity.",
        "note": (
            "Operational and life-cycle figures differ; any yearly fallback is "
            "explicitly included in this weighted total."
        ),
    }
    result["mix"]["licence"] = "; ".join(
        sorted({entry.get("licence", "not stated") for entry in days.values() if entry})
    )
    result["provenance"] += [day_provenance(entry, day) for day, entry in days.items() if entry]
    result["live"]["note"] = (
        "Live shares for the recorded hours; yearly figures fill uncovered energy. "
        + " ".join(sorted({entry.get("note", "") for entry in days.values() if entry}))
    )
    return result


def _describe_live(grid: dict, *, brief: bool = False) -> str:
    from .regions import find

    region, mix, emissions = grid["region"], grid["mix"], grid["emissions"]
    days = ", ".join(mix["period"])
    what = f"live mix from {mix['provider']} for {days}, at the level of the {mix['level']}"
    if brief:
        return f"Region: {region['name']} ({region['code']}); {what}\n" + _sources(
            grid["by_source"][:3], amounts=False
        )
    kinds = _kinds(emissions)
    lines = [
        f"Where the electricity came from: {region['name']} ({region['code']}); {what}.",
        f"  {mix['live_fraction']:.1%} of this run's energy fell in a published interval"
        + ("." if mix["live_fraction"] >= 0.9995 else "; the rest uses the yearly mix."),
        "  " + _sources(grid["by_source"], amounts=False) + ".",
        f"  Emissions: {_grams(emissions.get('g_co2e'))}"
        + (
            f" ({emissions['g_co2e_per_kwh']:.0f} g/kWh)"
            if emissions.get("g_co2e_per_kwh") is not None
            else ""
        )
        + f"; {emissions['method']}; {emissions['scope']}; {emissions.get('basis', mix['basis'])}"
        + (f"; intervals: {kinds}." if kinds else "."),
    ]
    yearly = grid["yearly"]
    area = find(yearly["mix"]["from"])["name"]
    year = str(yearly["mix"]["period"]).removeprefix("year ")
    same = (
        "life-cycle too"
        if emissions["scope"] == "life-cycle"
        else "life-cycle: not the same quantity"
    )
    lines.append(
        f"  For comparison, the yearly mix of {area} ({year}) would give "
        f"{_grams(yearly['emissions']['g_co2e'])} ({same})."
    )
    attributions = sorted({p["attribution"] for p in grid["provenance"] if p.get("attribution")})
    lines.append(
        "  "
        + "; ".join(
            [*attributions, f"{yearly['mix']['provider']}, {year}, {yearly['mix']['licence']}"]
        )
        + "."
    )
    return "\n".join(lines)
