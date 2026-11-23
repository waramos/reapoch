"""Rebuild the bundled tables of how each country's electricity is made.

    python scripts/build_grid_tables.py release_generation_yearly_global.csv

The input is Ember's "Yearly Electricity Data" as one CSV file, downloaded by hand from
ember-energy.org (licence CC BY 4.0). Nothing here fetches it: the tool ships the tables,
so that a country's yearly mix and carbon intensity need no network at all.

Two files are written beside the store's code, both from the same rows, so that they agree:

- `carbon_intensity.csv`: one row for each area, the emissions intensity of all generation
  in the latest year that has one.
- `generation_mix.csv`: for the same area and year, one row for each kind of generation:
  its share of generation and its own emissions intensity.

Standard library only.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parents[1] / "src" / "training_tracker" / "store" / "data"
TOTAL = "Total generation"
# Imports are not generation: Ember gives them beside the sources, with no intensity.
NOT_GENERATION = {"Net imports"}


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def latest_rows(rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    """For each area with a code, the latest year that has an intensity for all generation.

    The world has no ISO code in Ember's file; it is kept under `WLD`.
    """
    by_area: dict[str, dict[int, list[dict[str, str]]]] = {}
    for row in rows:
        code = row["ISO 3 code"].strip() or ("WLD" if row["Area"] == "World" else "")
        if code and row["Year"].strip().isdigit():
            by_area.setdefault(code, {}).setdefault(int(row["Year"]), []).append(row)
    found: dict[str, dict[str, Any]] = {}
    for code, years in by_area.items():
        for year in sorted(years, reverse=True):
            total = next((r for r in years[year] if r["Electricity source"] == TOTAL), None)
            intensity = _number(total["Emissions intensity (gCO2e/kWh)"]) if total else None
            if intensity is None:
                continue
            sources = []
            for row in years[year]:
                if row["Is aggregated source"] != "False":
                    continue
                if row["Electricity source"] in NOT_GENERATION:
                    continue
                share = _number(row["Share of generation (%)"])
                if share is None:
                    continue
                own = _number(row["Emissions intensity (gCO2e/kWh)"])
                sources.append((row["Electricity source"], share, own))
            found[code] = {
                "area": total["Area"],
                "year": year,
                "intensity": intensity,
                "sources": sorted(sources),
            }
            break
    return found


def write_tables(found: dict[str, dict[str, Any]], out_dir: Path) -> tuple[int, int]:
    """Write both tables with `\\n` line endings; the counts of rows written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mix_rows = 0
    with (
        open(out_dir / "carbon_intensity.csv", "w", encoding="utf-8", newline="") as carbon,
        open(out_dir / "generation_mix.csv", "w", encoding="utf-8", newline="") as mix,
    ):
        carbon_out = csv.writer(carbon, lineterminator="\n")
        mix_out = csv.writer(mix, lineterminator="\n")
        carbon_out.writerow(["iso3", "area", "year", "g_co2e_per_kwh"])
        mix_out.writerow(["iso3", "area", "year", "source", "share_percent", "g_co2e_per_kwh"])
        # Countries by code, and the world after them.
        for code in sorted(found, key=lambda c: (c == "WLD", c)):
            entry = found[code]
            carbon_out.writerow([code, entry["area"], entry["year"], f"{entry['intensity']:g}"])
            for source, share, own in entry["sources"]:
                own_text = "" if own is None else f"{own:g}"
                mix_out.writerow(
                    [code, entry["area"], entry["year"], source, f"{share:g}", own_text]
                )
                mix_rows += 1
    return len(found), mix_rows


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (1, 2):
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    with open(args[0], encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    out_dir = Path(args[1]) if len(args) == 2 else DATA
    areas, mix_rows = write_tables(latest_rows(rows), out_dir)
    print(f"{areas} areas, {mix_rows} rows of generation mix, written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
