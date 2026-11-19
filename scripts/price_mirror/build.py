"""Build a static daily price mirror without reading installation settings."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

from training_tracker._util import atomic_write_json, read_json
from training_tracker.store import _daycache, prices


def build(sources, output, *, today=None, opener=urlopen, sleep=time.sleep, clock=time.monotonic):
    """Fetch today and tomorrow, keeping complete published days."""
    today = today or datetime.now(UTC).date()
    last = {}
    for source in sources:
        provider, zone = prices.source_parts(source)
        for day in (today, today + timedelta(days=1)):
            path = Path(output) / "v1" / "prices" / provider / quote(zone, safe="") / f"{day}.json"
            existing = read_json(path, {})
            if existing.get("complete"):
                continue

            def paced(request, timeout, provider=provider):
                if provider in last:
                    sleep(max(0, 30 - (clock() - last[provider])))
                last[provider] = clock()
                return opener(request, timeout=timeout)

            try:
                entry = prices.fetch_provider_day(
                    source, day, request=lambda url: _daycache.request(url, opener=paced)
                )
            except HTTPError as exc:
                if exc.code == 404:
                    continue
                raise
            except ValueError as exc:
                if "has no price for" in str(exc):
                    continue
                raise
            entry.update(
                mirrored_at=time.time(),
                licence=prices.PROVIDERS[provider]["terms"]["licence"],
                attribution=(
                    f"Source: {prices.PROVIDERS[provider]['name']}; {entry['licence']}; "
                    "converted to per kWh and UTC intervals"
                ),
            )
            if entry["licence"].startswith("CC BY 4.0"):
                entry["attribution"] += "; https://creativecommons.org/licenses/by/4.0/"
            entry["intervals"] = [list(row) for row in entry["intervals"]]
            prices.validate_mirror(entry, source, day)
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(path, entry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path(__file__).with_name("sources.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.sources.open(encoding="utf-8") as handle:
        sources = json.load(handle)
    if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
        parser.error("sources must be a JSON list of provider:zone strings")
    build(sources, args.output)


if __name__ == "__main__":
    main()
