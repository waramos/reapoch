"""Rebuild the dashboard's world map from Natural Earth's country shapes.

    python scripts/build_world_map.py ne_110m_admin_0_countries.geojson

The input is Natural Earth's "Admin 0 - Countries" at 1:110m as GeoJSON, downloaded by
hand from naturalearthdata.com (public domain). The output, `web/src/worldmap.json`, holds
one SVG path for each country, already projected, so the dashboard draws the map with no
mapping library and no request to a map service.

At this scale small countries and islands have no shape; the dashboard's list of regions
has them all the same.

Standard library only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

OUT = Path(__file__).resolve().parents[1] / "web" / "src" / "worldmap.json"
WIDTH = 1000.0
# A plain grid of longitude and latitude, cut above Greenland's tip and below Cape Horn:
# Antarctica would take a quarter of the picture and has no electricity grid to choose.
NORTH, SOUTH = 84.0, -58.0
HEIGHT = WIDTH * (NORTH - SOUTH) / 360.0
# Natural Earth gives -99 where a territory's code is disputed; these are the codes the
# tool's own tables use for the same places.
CODES = {"KOS": "XKX"}


def country_code(properties: dict[str, Any]) -> str:
    code = properties.get("ISO_A3_EH") or "-99"
    if code == "-99":
        code = properties.get("ADM0_A3") or ""
    return CODES.get(code, code)


def project(lon: float, lat: float) -> tuple[float, float]:
    x = (lon + 180.0) / 360.0 * WIDTH
    y = (NORTH - min(max(lat, SOUTH), NORTH)) / (NORTH - SOUTH) * HEIGHT
    return round(x, 1), round(y, 1)


def ring_path(ring: list[list[float]]) -> str:
    """One closed outline as an SVG path, or nothing when it collapses at this scale."""
    points: list[tuple[float, float]] = []
    for lon, lat in ring:
        point = project(lon, lat)
        if not points or point != points[-1]:
            points.append(point)
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    if len(points) < 3:
        return ""
    return "M" + "L".join(f"{x:g} {y:g}" for x, y in points) + "Z"


def country_path(geometry: dict[str, Any]) -> str:
    polygons = (
        geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    )
    return "".join(ring_path(ring) for polygon in polygons for ring in polygon)


def build(collection: dict[str, Any]) -> dict[str, Any]:
    countries = []
    for feature in collection["features"]:
        properties = feature["properties"]
        code = country_code(properties)
        path = country_path(feature["geometry"])
        if code == "ATA" or not code or not path:
            continue
        countries.append({"iso3": code, "name": properties.get("NAME_LONG") or code, "d": path})
    countries.sort(key=lambda country: country["iso3"])
    return {
        "source": "Natural Earth, Admin 0 - Countries, 1:110m (public domain)",
        "width": WIDTH,
        "height": round(HEIGHT, 1),
        "countries": countries,
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (1, 2):
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    with open(args[0], encoding="utf-8") as handle:
        world = build(json.load(handle))
    out = Path(args[1]) if len(args) == 2 else OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(world, ensure_ascii=False, separators=(",", ":"))
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text + "\n")
    print(f"{len(world['countries'])} countries, {len(text) // 1024} kB, written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
