"""Bounded requests and serialised daily caches for opt-in electricity data."""

from __future__ import annotations

import csv
import hashlib
import math
import os
import sys
import time
import zipfile
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .._util import atomic_write_json, private_mkdir, read_json
from .trash import _try_lock, _unlock

USER_AGENT = "energy-price-client/1.0"
MAX_RESPONSE = 2 * 1024 * 1024
MAX_WAIT = 5.0
RETRY_FAILED = 3600.0
RETRY_PARTIAL = 6 * 3600.0
SETTLED_AFTER = 36 * 3600.0
RETRY_SETTLED = 24 * 3600.0


_CACHE_ONLY = ContextVar("energy_cache_only", default=False)


def row_seconds(stamps: list[float]) -> list[float]:
    """How long each row of a series of rising start times lasts.

    A row lasts until the next one when a neighbouring pair is as far apart: that is the
    series' step there, and a day that changes from hours to quarter hours keeps both.
    A distance no neighbour shares is a stamp the source left out, and the row lasts as
    long as the shorter step beside it. The last row lasts as long as the one before it.
    No row lasts longer than its own day (the stamps are seconds of UTC): a day that ends
    on a shorter step, or with its last rows left out, would otherwise reach into the next
    and be refused whole.
    """
    gaps = [b - a for a, b in zip(stamps, stamps[1:], strict=False)]
    seconds = []
    for i, gap in enumerate(gaps):
        beside = [gaps[j] for j in (i - 1, i + 1) if 0 <= j < len(gaps)]
        seconds.append(gap if not beside or gap in beside else min(gap, *beside))
    seconds.append(seconds[-1])
    return [min(lasts, 86400 - stamp % 86400) for stamp, lasts in zip(stamps, seconds, strict=True)]


@contextmanager
def cache_only():
    """Read electricity caches without fetching or waiting in this context."""
    token = _CACHE_ONLY.set(True)
    try:
        yield
    finally:
        _CACHE_ONLY.reset(token)


def use_problem(provider: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    """Explain when a source's use restriction excludes this installation."""
    if (
        provider.get("terms", {}).get("personal_only") is True
        and cfg.get("use", "personal") == "enterprise"
    ):
        return (
            f"{provider['name']} is kept for personal use, and energy.use is enterprise here. "
            f"{provider['terms']['note']}"
        )
    return None


def request(url: str, *, opener=urlopen, label="price") -> bytes:
    """Fetch a bounded response, honouring offline mode even for direct callers."""
    if _CACHE_ONLY.get() or os.environ.get("TT_OFFLINE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        raise ValueError("TT_OFFLINE is set")
    for attempt in range(2):
        try:
            with opener(Request(url, headers={"User-Agent": USER_AGENT}), timeout=20) as response:
                body = response.read(MAX_RESPONSE + 1)
            if len(body) > MAX_RESPONSE:
                raise ValueError(f"{label} response exceeds 2 MB")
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
    raise ValueError(f"{label} request failed")


def get_day(
    source: str,
    day: date,
    *,
    directory,
    providers,
    validate,
    fetch,
    label="price",
    refresh: bool = False,
    required: bool = False,
    cache_only: bool = False,
    lock=_try_lock,
) -> dict[str, Any] | None:
    """Serialise source updates so concurrent readers cannot duplicate a fetch."""
    validate(source)
    if (
        _CACHE_ONLY.get()
        or cache_only
        or os.environ.get("TT_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}
    ):
        return _get_day(
            source,
            day,
            required=required,
            cache_only=True,
            directory=directory,
            providers=providers,
            validate=validate,
            fetch=fetch,
            label=label,
        )
    path = directory() / (hashlib.sha256(source.encode()).hexdigest() + ".lock")
    try:
        private_mkdir(path.parent)
        with path.open("a+b") as handle:
            locked = lock(handle.fileno())
            try:
                return _get_day(
                    source,
                    day,
                    refresh=refresh,
                    required=required,
                    cache_only=locked is not True,
                    directory=directory,
                    providers=providers,
                    validate=validate,
                    fetch=fetch,
                    label=label,
                )
            finally:
                if locked:
                    _unlock(handle.fileno())
    except OSError:
        return _get_day(
            source,
            day,
            required=required,
            cache_only=True,
            directory=directory,
            providers=providers,
            validate=validate,
            fetch=fetch,
            label=label,
        )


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
    return waited >= (RETRY_FAILED if entry.get("error") else RETRY_PARTIAL)


def _get_day(
    source: str,
    day: date,
    *,
    refresh: bool = False,
    required: bool = False,
    cache_only: bool = False,
    directory,
    providers,
    validate,
    fetch,
    label,
) -> dict[str, Any] | None:
    """Read or fetch a day, remembering failures and limiting how often it is asked for."""
    provider, _ = validate(source)
    name = providers[provider]["name"]
    path = directory() / (hashlib.sha256(source.encode()).hexdigest() + ".json")
    cached = read_json(path, {})
    days = cached.get("days", {}) if isinstance(cached, dict) else {}
    if not isinstance(days, dict):
        days = {}
    key = day.isoformat()
    entry = days.get(key, {})
    if not isinstance(entry, dict):
        entry = {}
    offline = _CACHE_ONLY.get() or os.environ.get("TT_OFFLINE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    now = time.time()
    if offline or cache_only or not (refresh or _due(entry, day, now)):
        if required and not entry.get("intervals"):
            if _CACHE_ONLY.get():
                raise ValueError(f"cache-only mode: no {label} for {key} is in the cache")
            if offline:
                raise ValueError(f"TT_OFFLINE is set and no {label} for {key} is in the cache")
            if cache_only:
                raise ValueError(f"another command is fetching from {name}; try again shortly")
            raise ValueError(entry.get("error") or f"{name} had no {label} for {key}")
        return {**entry, "cached": True} if entry.get("intervals") else None
    used_cache = True
    try:
        result = fetch(source, day)
        entry = {**result, "attempted_at": now}
        used_cache = False
        print(f"fetched the {label} of {key} from {name}", file=sys.stderr)
    except (
        OSError,
        HTTPException,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        csv.Error,
        zipfile.BadZipFile,
    ) as exc:
        # The network failing and the provider answering with nothing are retried differently.
        answered = not isinstance(exc, OSError | HTTPException) or isinstance(exc, HTTPError)
        entry = {**entry, "attempted_at": now, "error": str(exc), "answered": answered}
        if not required:
            print(f"no {label} of {key} from {name}: {exc}", file=sys.stderr)
    days[key] = entry
    try:
        atomic_write_json(path, {"source": source, "days": days})
    except OSError:
        pass
    if required and not entry.get("intervals"):
        raise ValueError(entry.get("error") or f"{name} had no {label} for {key}")
    return {**entry, "cached": used_cache} if entry.get("intervals") else None
