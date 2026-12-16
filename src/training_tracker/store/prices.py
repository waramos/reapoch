"""Opt-in electricity prices and their local daily cache. Standard library only."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import statistics
import time
import zipfile
from bisect import bisect_left, bisect_right
from datetime import UTC, date, datetime, timedelta
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener, urlopen

from .. import settings
from ..paths import prices_dir
from . import _daycache
from .trash import _try_lock

# Retain these names for clients of the price module; both caches share their limits.
USER_AGENT = _daycache.USER_AGENT
MAX_RESPONSE = _daycache.MAX_RESPONSE
MAX_UNPACKED = 5 * 1024 * 1024
MAX_WAIT = _daycache.MAX_WAIT
RETRY_FAILED = _daycache.RETRY_FAILED
RETRY_PARTIAL = _daycache.RETRY_PARTIAL
SETTLED_AFTER = _daycache.SETTLED_AFTER
RETRY_SETTLED = _daycache.RETRY_SETTLED
_OASIS_ERROR = re.compile(r"<(?:\w+:)?(?:ERR_CODE|ERR_DESC)>([^<]*)<")
DEFAULT_MIRROR_SOURCES = {"energinet:DK1", "energinet:DK2"}
WHOLESALE = (
    "wholesale day-ahead price (not what a household pays: delivery, fees and taxes are not in it)"
)


def _timestamp(value: str) -> float:
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return stamp.replace(tzinfo=stamp.tzinfo or UTC).timestamp()


def _number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("invalid price")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite price")
    return result


def _charts(body: bytes) -> tuple[list[list[Any]], str, str | None]:
    data = json.loads(body)
    if data["unit"].replace(" ", "") != "EUR/MWh":
        raise ValueError("Energy-Charts returned an unknown price unit")
    stamps, values = data["unix_seconds"], data["price"]
    if len(stamps) != len(values) or len(stamps) < 2:
        raise ValueError("Energy-Charts returned incomplete timestamp arrays")
    rows = []
    stamps = [_number(stamp) for stamp in stamps]
    # A stamp that does not follow the one before it would give a row no length, or one
    # reaching back over other rows, whether or not that row carries a price.
    if any(b <= a for a, b in zip(stamps, stamps[1:], strict=False)):
        raise ValueError("Energy-Charts returned timestamps out of order")
    # A stamp the source left out leaves that time without a price, and the day
    # incomplete; a change of step within the day keeps each row its own length.
    for start, seconds, value in zip(stamps, _daycache.row_seconds(stamps), values, strict=True):
        if value is not None:
            rows.append([start, start + seconds, _number(value) / 1000, "EUR"])
    return rows, str(data.get("license_info", "")), None


def _mean_rate(intervals: list[Any]) -> float:
    """The day's mean price by the time each price held, not by the number of rows."""
    seconds = sum(max(0.0, r[1] - r[0]) for r in intervals)
    if seconds <= 0:
        return statistics.mean(r[2] for r in intervals)
    return sum(r[2] * max(0.0, r[1] - r[0]) for r in intervals) / seconds


def _energinet(body: bytes) -> tuple[list[list[Any]], str, str | None]:
    rows = []
    for record in json.loads(body)["records"]:
        if record.get("DayAheadPriceEUR") is not None:
            start = _timestamp(record["TimeUTC"])
            rows.append([start, start + 900, _number(record["DayAheadPriceEUR"]) / 1000, "EUR"])
    return rows, "CC BY 4.0; Source: Energinet (www.energidataservice.dk)", None


def _octopus(body: bytes) -> tuple[list[list[Any]], str, str | None]:
    data = json.loads(body)
    return (
        [
            [
                _timestamp(r["valid_from"]),
                _timestamp(r["valid_to"]),
                _number(r["value_inc_vat"]) / 100,
                "GBP",
            ]
            for r in data["results"]
        ],
        "Source: Octopus Energy, standard unit rates (its figure including VAT)",
        data.get("next"),
    )


def _caiso(body: bytes) -> tuple[list[list[Any]], str, str | None]:
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        members = archive.infolist()
        if len(members) != 1 or members[0].file_size > MAX_UNPACKED:
            raise ValueError("CAISO response has an oversized or unexpected ZIP member")
        with archive.open(members[0]) as handle:
            raw = handle.read(MAX_UNPACKED + 1)
        if len(raw) > MAX_UNPACKED:
            raise ValueError("CAISO response exceeds 5 MB unpacked")
        content = raw.decode("utf-8-sig")
        if members[0].filename.lower().endswith(".xml") or content.lstrip().startswith("<"):
            # OASIS sends an XML document in place of the prices when it refuses a request.
            found = " ".join(" ".join(text.split()) for text in _OASIS_ERROR.findall(content))
            raise ValueError("CAISO OASIS answered: " + (found or "an error it did not name"))
        rows = [
            [
                _timestamp(r["INTERVALSTARTTIME_GMT"]),
                _timestamp(r["INTERVALENDTIME_GMT"]),
                _number(r["MW"]) / 1000,
                "USD",
            ]
            for r in csv.DictReader(io.StringIO(content))
            if r["LMP_TYPE"] == "LMP"
        ]
    return rows, "Source: CAISO OASIS", None


def _eastern_offset(local: datetime, *, repeated: bool = False) -> int:
    """Eastern UTC offset under the US rule used since 2007, without zone data."""
    march = datetime(local.year, 3, 1)
    november = datetime(local.year, 11, 1)
    start = march + timedelta(days=(6 - march.weekday()) % 7 + 7, hours=2)
    end = november + timedelta(days=(6 - november.weekday()) % 7, hours=2)
    # The file lists the daylight occurrence of the repeated hour first.
    if end - timedelta(hours=1) <= local < end and repeated:
        return -5
    return -4 if start <= local < end else -5


def _nyiso(body: bytes, zone: str) -> tuple[list[list[Any]], str, None]:
    rows = []
    seen = set()
    for record in csv.DictReader(io.StringIO(body.decode("utf-8-sig"))):
        if record["Name"] != zone:
            continue
        local = datetime.strptime(record["Time Stamp"], "%m/%d/%Y %H:%M")
        offset = _eastern_offset(local, repeated=local in seen)
        seen.add(local)
        start = (local.replace(tzinfo=UTC) - timedelta(hours=offset)).timestamp()
        rows.append([start, start + 3600, _number(record["LBMP ($/MWHr)"]) / 1000, "USD"])
    return rows, "Source: NYISO", None


def _charts_query(zone: str, day: date) -> dict[str, Any]:
    # Date-only bounds use the bidding zone's day, which can start before UTC midnight.
    return {"bzn": zone, "start": day.isoformat(), "end": (day + timedelta(days=1)).isoformat()}


def _energinet_query(zone: str, day: date) -> dict[str, Any]:
    return {
        "start": f"{day - timedelta(days=1)}T00:00",
        "end": f"{day + timedelta(days=2)}T00:00",
        "filter": json.dumps({"PriceArea": [zone]}),
        "limit": 400,
    }


def _octopus_query(zone: str, day: date) -> dict[str, Any]:
    return {
        "period_from": f"{day}T00:00:00Z",
        "period_to": f"{day + timedelta(days=1)}T00:00:00Z",
        "page_size": 200,
    }


def _caiso_query(zone: str, day: date) -> dict[str, Any]:
    # Include the preceding Pacific market day to cover the UTC day's early hours.
    return {
        "queryname": "PRC_LMP",
        "startdatetime": (day - timedelta(days=1)).strftime("%Y%m%dT07:00-0000"),
        "enddatetime": (day + timedelta(days=1)).strftime("%Y%m%dT09:00-0000"),
        "version": 12,
        "resultformat": 6,
        "market_run_id": "DAM",
        "node": zone,
    }


PROVIDERS = {
    "energy-charts": {
        "name": "Fraunhofer ISE Energy-Charts",
        "base": "https://api.energy-charts.info/price",
        "pattern": (
            r"(?:[A-Z0-9]{2,4}(?:-[A-Z0-9]{2,4})?|"
            r"IT-(?:North|Centre-North|Centre-South|South|Calabria|Sicily|Sardinia))"
        ),
        "parser": _charts,
        "query": _charts_query,
        "kind": WHOLESALE,
    },
    "energinet": {
        "name": "Energinet",
        "base": "https://api.energidataservice.dk/dataset/DayAheadPrices",
        "pattern": r"[A-Z]{2}[0-9]?",
        "parser": _energinet,
        "query": _energinet_query,
        "kind": WHOLESALE,
    },
    "octopus-agile": {
        "name": "Octopus Energy Agile",
        "base": "https://api.octopus.energy/v1/products/{product}/electricity-tariffs/E-1R-{product}-{region}/standard-unit-rates/",
        "pattern": r"AGILE-[0-9]{2}-[0-9]{2}-[0-9]{2}:[A-HJ-NP]",
        "parser": _octopus,
        "query": _octopus_query,
        "kind": "retail tariff's unit rate (the standing charge is not in it)",
    },
    "caiso": {
        "name": "CAISO OASIS",
        "base": "https://oasis.caiso.com/oasisapi/SingleZip",
        "pattern": r"[A-Z0-9][A-Z0-9_-]{0,79}",
        "parser": _caiso,
        "query": _caiso_query,
        "kind": WHOLESALE,
    },
    "nyiso": {
        "name": "NYISO",
        "base": "https://mis.nyiso.com/public/csv/damlbmp/",
        "pattern": r"[A-Z0-9][A-Z0-9 .]{0,23}",
        "kind": WHOLESALE,
    },
}


def _terms(
    licence="not confirmed",
    commercial_reuse="not confirmed",
    personal_only="not confirmed",
    needs_key="not confirmed",
    direct_calls="not confirmed",
    note="Check the source's terms before reuse.",
):
    return dict(
        licence=licence,
        commercial_reuse=commercial_reuse,
        personal_only=personal_only,
        needs_key=needs_key,
        direct_calls=direct_calls,
        note=note,
        checked="2026-11-18",
    )


PROVIDERS["energy-charts"]["terms"] = _terms(
    (
        "CC BY 4.0 by default; prices only for listed zones (including DE-LU, DK1, DK2); "
        "others private and internal use only"
    ),
    "some",
    needs_key=False,
    direct_calls="welcome",
    note=(
        "Check the bidding-zone licence list, cache replies and keep below "
        "two requests a minute per address."
    ),
)
PROVIDERS["energinet"]["terms"] = _terms(
    "CC BY 4.0",
    "yes",
    needs_key=False,
    direct_calls="asks not to",
    note=(
        "Distributed applications should use a mirror; "
        "keep Energinet attribution when redistributing."
    ),
)
PROVIDERS["caiso"]["terms"] = _terms(
    "CAISO public-service terms (not an open licence)",
    note="Read CAISO's terms before reuse and avoid excessive automated requests.",
)
PROVIDERS["nyiso"]["terms"] = _terms()
PROVIDERS["octopus-agile"]["terms"] = _terms(
    note="The API was made public for home automation; check permission before redistributing."
)


def terms_lines(terms):
    return [
        f"Licence: {terms['licence']}; commercial reuse: {terms['commercial_reuse']}.",
        (
            f"Personal-only service: {terms['personal_only']}; "
            f"own key needed: {terms['needs_key']}; direct calls: {terms['direct_calls']}."
        ),
        f"{terms['note']} Checked {terms['checked']}.",
    ]


def source_parts(source: str) -> tuple[str, str]:
    """Validate the source before using any of it in a request."""
    provider, _, zone = source.partition(":")
    if provider not in PROVIDERS or not re.fullmatch(PROVIDERS[provider]["pattern"], zone):
        raise ValueError("unknown provider or malformed zone; providers: " + ", ".join(PROVIDERS))
    return provider, zone


def mirror_base(source: str) -> str:
    """Limit the built-in mirror to sources it carries."""
    config = settings.load()
    if config.sources["energy.mirror"] == "default" and source not in DEFAULT_MIRROR_SOURCES:
        return ""
    return config.get("energy.mirror")


def check_use(source: str) -> None:
    """Refuse a restricted price source before reading its cache or fetching it."""
    provider, _ = source_parts(source)
    cfg = settings.load().section("energy")
    problem = _daycache.use_problem(PROVIDERS[provider], cfg)
    if problem:
        raise ValueError(problem)
    if (
        PROVIDERS[provider]["terms"]["direct_calls"] == "asks not to"
        and cfg.get("use") == "enterprise"
        and not mirror_base(source)
    ):
        raise ValueError(
            f"{PROVIDERS[provider]['name']} prefers a mirror: set energy.mirror for enterprise use"
        )


def _url(provider: str, zone: str, day: date) -> str:
    spec = PROVIDERS[provider]
    if provider == "nyiso":
        return spec["base"] + day.strftime("%Y%m%d") + "damlbmp_zone.csv"
    product, _, region = zone.partition(":")
    base = spec["base"].format(product=quote(product, safe=""), region=quote(region, safe=""))
    return base + "?" + urlencode(spec["query"](zone, day))


def _request(url: str) -> bytes:
    return _daycache.request(url, opener=urlopen)


def fetch_provider_day(source: str, day: date) -> dict[str, Any]:
    """Fetch one UTC day's intervals from a fixed provider."""
    provider, zone = source_parts(source)
    spec = PROVIDERS[provider]
    url = _url(provider, zone, day)
    rows = []
    licence = ""
    if provider == "nyiso":
        licence = "Source: NYISO"
        for local_day in (day - timedelta(days=1), day):
            try:
                parsed, licence, _ = _nyiso(_request(_url(provider, zone, local_day)), zone)
                rows.extend(parsed)
            except HTTPError as exc:
                if exc.code != 404:
                    raise
    else:
        for _ in range(5):
            parsed, licence, next_url = spec["parser"](_request(url))
            rows.extend(parsed)
            if not next_url:
                break
            # Pagination must not turn a fixed provider into an arbitrary URL fetcher.
            if (
                provider != "octopus-agile"
                or not next_url.startswith(url.split("?")[0] + "?")
                or urlsplit(next_url).netloc != urlsplit(spec["base"]).netloc
            ):
                raise ValueError("untrusted price pagination URL")
            url = next_url
        else:
            raise ValueError("too many price pages")
    start = datetime.combine(day, datetime.min.time(), UTC).timestamp()
    end = start + 86400
    intervals = sorted({tuple(r) for r in rows if start <= r[0] < end})
    if not intervals:
        raise ValueError(f"{spec['name']} has no price for {day} (not published, or not kept)")
    cursor = start
    covered = 0.0
    currencies = set()
    for a, b, price, currency in intervals:
        if not all(math.isfinite(v) for v in (a, b, price)) or b <= a or b > end or a < cursor:
            raise ValueError("invalid or overlapping price intervals")
        currencies.add(currency)
        covered += b - a
        cursor = b
    if len(currencies) > 1:
        raise ValueError("price response mixes currencies")
    return {
        "date": day.isoformat(),
        "zone": zone,
        "unit": "currency/kWh",
        "terms": dict(spec["terms"]),
        "intervals": intervals,
        "fetched_at": time.time(),
        "provider": spec["name"],
        "source": source,
        "kind": spec["kind"],
        "licence": licence,
        "complete": covered == 86400,
    }


class _MirrorRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(req.full_url).netloc != urlsplit(newurl).netloc:
            raise ValueError("mirror redirect to another host refused")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def mirror_url(base, source, day):
    parts = urlsplit(base)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.netloc
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
    ):
        raise ValueError(
            "energy.mirror must be an HTTP(S) base URL without credentials, query or fragment"
        )
    provider, zone = source_parts(source)
    return f"{base.rstrip('/')}/v1/prices/{provider}/{quote(zone, safe='')}/{day}.json"


def validate_mirror(entry, source, day):
    provider, zone = source_parts(source)
    if not isinstance(entry, dict) or any(
        entry.get(k) != v
        for k, v in {
            "date": str(day),
            "zone": zone,
            "source": source,
            "unit": "currency/kWh",
            "provider": PROVIDERS[provider]["name"],
            "kind": PROVIDERS[provider]["kind"],
        }.items()
    ):
        raise ValueError("mirror has wrong date, zone, source or units")
    for key in ("licence", "attribution"):
        if not isinstance(entry.get(key), str) or not entry[key]:
            raise ValueError("mirror lacks licence or attribution")
    for key in ("fetched_at", "mirrored_at"):
        if (
            not isinstance(entry.get(key), (int, float))
            or isinstance(entry[key], bool)
            or not math.isfinite(entry[key])
            or entry[key] < 0
        ):
            raise ValueError("invalid mirror timestamp")
    # The terms a mirror carries are a record of what its builder knew, kept as provenance.
    # They are not compared with this installation's own: the two are different versions of
    # the tracker more often than not, and decisions here use this installation's terms.
    terms = entry.get("terms")
    if (
        not isinstance(terms, dict)
        or set(terms) != set(PROVIDERS[provider]["terms"])
        or any(not isinstance(v, (str, bool)) or len(str(v)) > 400 for v in terms.values())
        or type(entry.get("complete")) is not bool
    ):
        raise ValueError("invalid mirror terms or completeness")
    rows = entry.get("intervals")
    if not isinstance(rows, list) or not rows or len(rows) > 86400:
        raise ValueError("invalid mirror intervals")
    start = datetime.combine(day, datetime.min.time(), UTC).timestamp()
    cursor, covered = start, 0
    money = {
        "energy-charts": "EUR",
        "energinet": "EUR",
        "octopus-agile": "GBP",
        "caiso": "USD",
        "nyiso": "USD",
    }[provider]
    for row in rows:
        if not isinstance(row, list) or len(row) != 4 or row[3] != money:
            raise ValueError("invalid mirror units")
        if any(type(v) not in (int, float) for v in row[:3]):
            raise ValueError("invalid mirror numbers")
        a, b, rate = [_number(v) for v in row[:3]]
        if a < cursor or b <= a or b > start + 86400:
            raise ValueError("invalid mirror intervals")
        covered += b - a
        cursor = b
    if entry["complete"] != (covered == 86400):
        raise ValueError("invalid mirror completeness")
    return {
        k: entry[k]
        for k in (
            "date",
            "zone",
            "source",
            "unit",
            "provider",
            "kind",
            "licence",
            "attribution",
            "fetched_at",
            "mirrored_at",
            "terms",
            "complete",
            "intervals",
        )
    }


def fetch_day(source: str, day: date) -> dict[str, Any]:
    """Try the optional static mirror before an allowed direct request."""
    check_use(source)
    base = mirror_base(source)
    provider, _ = source_parts(source)
    if base:
        try:
            raw = _daycache.request(
                mirror_url(base, source, day),
                opener=build_opener(_MirrorRedirect()).open,
                label="mirror",
            )
            entry = validate_mirror(json.loads(raw), source, day)
            return {**entry, "mirror": base, "origin": "mirror"}
        except HTTPError as exc:
            if exc.code != 404:
                raise
            # Only a provider that asks not to be called directly is held to the mirror. One
            # whose wishes are not confirmed is called as it was before there was a mirror.
            if PROVIDERS[provider]["terms"]["direct_calls"] == "asks not to":
                raise ValueError(
                    f"the mirror has no file for {source} on {day}, and "
                    f"{PROVIDERS[provider]['name']} asks not to be called directly"
                ) from None
    return {**fetch_provider_day(source, day), "origin": "provider"}


def get_day(
    source: str, day: date, *, refresh: bool = False, required: bool = False
) -> dict[str, Any] | None:
    """Read the shared daily cache with the price providers and directory."""
    check_use(source)
    entry = _daycache.get_day(
        source,
        day,
        directory=prices_dir,
        providers=PROVIDERS,
        validate=source_parts,
        fetch=fetch_day,
        refresh=refresh,
        required=required,
        lock=_try_lock,
    )
    if entry:
        entry.pop("cached", None)
    return entry


def _when(stamp: float) -> str:
    return datetime.fromtimestamp(stamp, UTC).strftime("%Y-%m-%d %H:%M UTC")


def describe(account: dict[str, Any]) -> str:
    """Say in sentences which price was applied, where it came from and what it leaves out."""
    if not account:
        return ""
    if account.get("problem"):
        return f"Price source {account['source']!r} cannot be used: {account['problem']}."
    money = account.get("currency") or ""
    text = f"Price: {account['source']}, {account['kind']}"
    if account.get("adder_per_kwh") is not None:
        text += f", plus the {account['adder_per_kwh']:g} per kWh you entered"
    text += "."
    days = account.get("days", {})
    missing = account.get("missing_days", [])
    if days and account.get("mean_price_per_kwh") is not None:
        text += f" Mean price applied: {account['mean_price_per_kwh']:g} {money}/kWh".rstrip()
        text += f"; {account.get('interval_fraction', 0):.1%} of the energy priced by interval"
        if account.get("daily_mean_kwh"):
            text += ", the rest at its day's mean"
        text += "."
    if missing:
        text += f" No price could be had for {', '.join(missing)}:"
        fallback = account.get("fallback_price_per_kwh")
        if fallback is None:
            text += " no price is entered to fall back on, so the cost is not computed."
        elif account.get("unpriced_kwh"):
            entered_in = account.get("fallback_currency") or "no named currency"
            text += (
                f" the entered price is in {entered_in} and the fetched one in {money},"
                " so the cost is not computed."
            )
        else:
            entered = f"{fallback:g} {account.get('fallback_currency') or ''}".rstrip()
            text += f" the entered fallback price of {entered}/kWh was used."
    for day, entry in days.items():
        state = "" if entry.get("complete") else ", day not complete"
        text += f" {day}: fetched {_when(entry['fetched_at'])}{state}."
    licences = sorted({entry["licence"] for entry in days.values() if entry.get("licence")})
    if licences:
        text += " " + "; ".join(licences) + "."
    return text


def describe_runs(accounts: list[tuple[str, dict[str, Any] | None]]) -> list[str]:
    """One line for each different price account among several runs, naming its runs."""
    lines: dict[str, list[str]] = {}
    for run_id, account in accounts:
        if account:
            lines.setdefault(describe(account), []).append(run_id)
    if len(lines) == 1:
        return list(lines)
    return [f"{', '.join(runs)}: {text}" for text, runs in lines.items()]


def _midnight(day: date) -> float:
    return datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()


def _priced_pieces(samples: list[tuple[float, ...]], day_entry: Any) -> Any:
    """Each stretch of power as energy in pieces that lie within one price interval.

    A stretch is `(start, end, watts at start, watts at end)`, the power between taken as a
    straight line. It is cut at every interval boundary and every UTC midnight inside it, so
    energy used either side of a price change is priced at its own rate. A stretch that ends
    exactly at midnight does not ask for the next day. `(stamp, joules, seconds)` is energy
    already placed at one moment and is passed through.
    """
    edges: dict[date, list[float]] = {}
    for sample in samples:
        if len(sample) == 3:
            yield sample[0], sample[1]
            continue
        a, b, p0, p1 = sample
        if b <= a:
            continue
        cuts = {a, b}
        day = datetime.fromtimestamp(a, UTC).date()
        while _midnight(day) < b:
            if a < _midnight(day):
                cuts.add(_midnight(day))
            entry = day_entry(day)
            if entry:
                if day not in edges:
                    edges[day] = sorted({t for r in entry["intervals"] for t in r[:2]})
                found = edges[day]
                cuts.update(found[bisect_right(found, a) : bisect_left(found, b)])
            day += timedelta(days=1)
        ordered = sorted(cuts)
        for start, end in zip(ordered, ordered[1:], strict=False):
            w0 = p0 + (p1 - p0) * (start - a) / (b - a)
            w1 = p0 + (p1 - p0) * (end - a) / (b - a)
            yield start, (w0 + w1) * (end - start) / 2


def price_samples(
    samples: list[tuple[float, ...]],
    source: str,
    fallback: float | None,
    currency: str | None,
    adder: float | None,
) -> dict[str, Any]:
    """Price measured energy at the interval that holds the time it was used."""
    try:
        provider, _ = source_parts(source)
        check_use(source)
    except ValueError as exc:
        # A mistyped setting must not stop a command that only reads a run: say so instead.
        return {
            "source": source,
            "problem": str(exc),
            "days": {},
            "missing_days": [],
            "fallback_kwh": 0.0,
            "mean_price_per_kwh": None,
            "cost": None,
            "currency": None,
        }
    days: dict[str, Any] = {}
    cost = 0.0
    priced = 0.0
    interval_kwh = 0.0
    mean_kwh = 0.0
    fallback_kwh = 0.0
    missing_kwh = 0.0
    fetched_currency = None

    def day_entry(day: date) -> Any:
        key = day.isoformat()
        if key not in days:
            days[key] = get_day(source, day)
        return days[key]

    starts: dict[date, list[float]] = {}
    for stamp, joules in _priced_pieces(samples, day_entry):
        day = datetime.fromtimestamp(stamp, UTC).date()
        entry = day_entry(day)
        kwh = joules / 3_600_000
        if entry:
            intervals = entry["intervals"]
            fetched_currency = intervals[0][3]
            # A day's intervals are sorted and apart (`fetch_provider_day`, `validate_mirror`).
            if day not in starts:
                starts[day] = [r[0] for r in intervals]
            index = bisect_right(starts[day], stamp) - 1
            match = intervals[index] if index >= 0 and stamp < intervals[index][1] else None
            rate = match[2] if match else _mean_rate(intervals)
            if match:
                interval_kwh += kwh
            else:
                mean_kwh += kwh
            rate += adder or 0
        else:
            fallback_kwh += kwh
            rate = fallback
        if rate is None:
            missing_kwh += kwh
        else:
            cost += kwh * rate
            priced += kwh
    # A manual price in another currency cannot be added to fetched money.
    incompatible = (
        fetched_currency
        and fallback_kwh
        and fallback is not None
        and (currency or "").upper() != fetched_currency.upper()
    )
    if incompatible:
        missing_kwh += fallback_kwh
    return {
        "source": source,
        "kind": PROVIDERS[provider]["kind"],
        # The intervals stay in the cache: an account names the days and where they came from.
        "days": {
            k: {
                "fetched_at": v["fetched_at"],
                "provider": v.get("provider"),
                "licence": v.get("licence", ""),
                "terms": v.get("terms", PROVIDERS[provider]["terms"]),
                "origin": v.get("origin", "provider"),
                "mirror": v.get("mirror"),
                "complete": bool(v.get("complete")),
                "intervals": len(v["intervals"]),
                "mean_per_kwh": _mean_rate(v["intervals"]),
            }
            for k, v in days.items()
            if v
        },
        "missing_days": [k for k, v in days.items() if not v],
        "adder_per_kwh": adder,
        "fallback_price_per_kwh": fallback,
        "fallback_currency": currency,
        "interval_fraction": interval_kwh / (interval_kwh + mean_kwh + fallback_kwh)
        if interval_kwh + mean_kwh + fallback_kwh
        else 0,
        "interval_kwh": interval_kwh,
        "daily_mean_kwh": mean_kwh,
        "fallback_kwh": fallback_kwh,
        "unpriced_kwh": missing_kwh,
        "mean_price_per_kwh": cost / priced if priced and not missing_kwh else None,
        "cost": cost if priced and not missing_kwh else None,
        "currency": fetched_currency or currency,
    }
