"""Opt-in electricity prices and their local daily cache. Standard library only."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import statistics
import sys
import time
import zipfile
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

from .._util import atomic_write_json, private_mkdir, read_json
from ..paths import prices_dir
from .trash import _try_lock, _unlock

# The provider sees a client name and the requested zone, never a run.
USER_AGENT = "energy-price-client/1.0"
MAX_RESPONSE = 2 * 1024 * 1024
MAX_UNPACKED = 5 * 1024 * 1024
# A command that prints a cost must not sit waiting because a provider said to come back later.
MAX_WAIT = 5.0
# When a cached day is asked for again. A complete day never is. A failed attempt is retried
# after an hour, so being offline does not make every command wait. A day the provider had
# only partly published is asked for a few times a day at most, and what it has a day and a
# half after the day ended is taken as all there will be.
RETRY_FAILED = 3600.0
RETRY_PARTIAL = 6 * 3600.0
SETTLED_AFTER = 36 * 3600.0
RETRY_SETTLED = 24 * 3600.0
_OASIS_ERROR = re.compile(r"<(?:\w+:)?(?:ERR_CODE|ERR_DESC)>([^<]*)<")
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
    for i, value in enumerate(values):
        start = _number(stamps[i])
        end = _number(stamps[i + 1]) if i + 1 < len(stamps) else start + start - stamps[i - 1]
        if value is not None:
            rows.append([start, end, _number(value) / 1000, "EUR"])
    return rows, str(data.get("license_info", "")), None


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
        "pattern": r"[A-Z0-9]{2,4}(?:-[A-Z0-9]{2,4})?",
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
}


def source_parts(source: str) -> tuple[str, str]:
    """Validate the source before using any of it in a request."""
    provider, _, zone = source.partition(":")
    if provider not in PROVIDERS or not re.fullmatch(PROVIDERS[provider]["pattern"], zone):
        raise ValueError("unknown provider or malformed zone; providers: " + ", ".join(PROVIDERS))
    return provider, zone


def _url(provider: str, zone: str, day: date) -> str:
    spec = PROVIDERS[provider]
    product, _, region = zone.partition(":")
    base = spec["base"].format(product=quote(product, safe=""), region=quote(region, safe=""))
    return base + "?" + urlencode(spec["query"](zone, day))


def _request(url: str) -> bytes:
    for attempt in range(2):
        try:
            with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=20) as response:
                body = response.read(MAX_RESPONSE + 1)
            if len(body) > MAX_RESPONSE:
                raise ValueError("price response exceeds 2 MB")
            return body
        except HTTPError as exc:
            if exc.code != 429 or attempt:
                raise
            retry = exc.headers.get("Retry-After", "0")
            try:
                delay = float(retry)
            except ValueError:
                delay = parsedate_to_datetime(retry).timestamp() - time.time()
            if not math.isfinite(delay):
                raise ValueError("invalid Retry-After") from None
            if delay > MAX_WAIT:
                raise ValueError(
                    f"the provider asked for {delay:.0f} s before another request"
                ) from None
            time.sleep(max(0, delay))
    raise ValueError("price request failed")


def fetch_day(source: str, day: date) -> dict[str, Any]:
    """Fetch one UTC day's intervals from a fixed provider."""
    provider, zone = source_parts(source)
    spec = PROVIDERS[provider]
    url = _url(provider, zone, day)
    rows = []
    licence = ""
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
        "intervals": intervals,
        "fetched_at": time.time(),
        "provider": spec["name"],
        "source": source,
        "kind": spec["kind"],
        "licence": licence,
        "complete": covered == 86400,
    }


def get_day(
    source: str, day: date, *, refresh: bool = False, required: bool = False
) -> dict[str, Any] | None:
    """Serialise source updates so concurrent readers cannot duplicate a fetch."""
    source_parts(source)
    if os.environ.get("TT_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}:
        return _get_day(source, day, required=required, cache_only=True)
    path = prices_dir() / (hashlib.sha256(source.encode()).hexdigest() + ".lock")
    try:
        private_mkdir(path.parent)
        with path.open("a+b") as handle:
            locked = _try_lock(handle.fileno())
            try:
                return _get_day(
                    source, day, refresh=refresh, required=required, cache_only=locked is not True
                )
            finally:
                if locked:
                    _unlock(handle.fileno())
    except OSError:
        return _get_day(source, day, required=required, cache_only=True)


def _due(entry: dict[str, Any], day: date, now: float) -> bool:
    """Whether a cached day should be asked for again."""
    if entry.get("complete"):
        return False
    waited = now - entry.get("attempted_at", 0)
    settled_at = datetime.combine(day, datetime.min.time(), UTC).timestamp() + 86400 + SETTLED_AFTER
    if not entry.get("intervals"):
        # A provider that answered, long after the day, that it has nothing will not change
        # its mind within the hour. A network failure might be over.
        answered = entry.get("answered") and entry.get("attempted_at", 0) >= settled_at
        return waited >= (RETRY_SETTLED if answered else RETRY_FAILED)
    if entry.get("fetched_at", 0) >= settled_at:
        return False
    return waited >= RETRY_PARTIAL


def _get_day(
    source: str,
    day: date,
    *,
    refresh: bool = False,
    required: bool = False,
    cache_only: bool = False,
) -> dict[str, Any] | None:
    """Read or fetch a day, remembering failures and limiting how often it is asked for."""
    provider, _ = source_parts(source)
    name = PROVIDERS[provider]["name"]
    path = prices_dir() / (hashlib.sha256(source.encode()).hexdigest() + ".json")
    cached = read_json(path, {})
    days = cached.get("days", {}) if isinstance(cached, dict) else {}
    if not isinstance(days, dict):
        days = {}
    key = day.isoformat()
    entry = days.get(key, {})
    if not isinstance(entry, dict):
        entry = {}
    offline = os.environ.get("TT_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}
    now = time.time()
    if offline or cache_only or not (refresh or _due(entry, day, now)):
        if required and not entry.get("intervals"):
            if offline:
                raise ValueError(f"TT_OFFLINE is set and no price for {key} is in the cache")
            if cache_only:
                raise ValueError(f"another command is fetching from {name}; try again shortly")
            raise ValueError(entry.get("error") or f"{name} had no price for {key}")
        return entry if entry.get("intervals") else None
    try:
        result = fetch_day(source, day)
        entry = {**result, "attempted_at": now}
        print(f"fetched the price of {key} from {name}", file=sys.stderr)
    except (OSError, HTTPException, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        # The network failing and the provider answering with nothing are retried differently.
        answered = not isinstance(exc, OSError | HTTPException) or isinstance(exc, HTTPError)
        entry = {**entry, "attempted_at": now, "error": str(exc), "answered": answered}
        if not required:
            print(f"no price of {key} from {name}: {exc}", file=sys.stderr)
    days[key] = entry
    try:
        atomic_write_json(path, {"source": source, "days": days})
    except OSError:
        pass
    if required and not entry.get("intervals"):
        raise ValueError(entry.get("error") or f"{name} had no price for {key}")
    return entry if entry.get("intervals") else None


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


def price_samples(
    samples: list[tuple[float, float, float]],
    source: str,
    fallback: float | None,
    currency: str | None,
    adder: float | None,
) -> dict[str, Any]:
    """Price trapezoid endpoint energy at the interval holding each sample."""
    try:
        provider, _ = source_parts(source)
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
    for stamp, joules, _seconds in samples:
        day = datetime.fromtimestamp(stamp, UTC).date()
        key = day.isoformat()
        if key not in days:
            days[key] = get_day(source, day)
        entry = days[key]
        kwh = joules / 3_600_000
        if entry:
            intervals = entry["intervals"]
            fetched_currency = intervals[0][3]
            match = next((r for r in intervals if r[0] <= stamp < r[1]), None)
            rate = match[2] if match else statistics.mean(r[2] for r in intervals)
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
        fetched_currency and fallback_kwh and fallback is not None and currency != fetched_currency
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
                "complete": bool(v.get("complete")),
                "intervals": len(v["intervals"]),
                "mean_per_kwh": statistics.mean(r[2] for r in v["intervals"]),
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
