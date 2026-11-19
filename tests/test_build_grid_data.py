"""The two scripts that rebuild bundled data: the yearly generation mix and the world map.

They are run by hand on files downloaded by hand, so the tests give them small made-up
inputs and check what they write. Nothing is downloaded.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from importlib import resources
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tables = _load("build_grid_tables")
world_map = _load("build_world_map")

HEADER = (
    "Area,ISO 3 code,Year,Area type,Electricity source,Is aggregated source,"
    "Share of generation (%),Emissions intensity (gCO2e/kWh)"
)


def _ember(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "ember.csv"
    path.write_text("\n".join([HEADER, *lines]) + "\n", encoding="utf-8")
    return path


def _read(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_the_latest_year_with_an_intensity_is_taken_and_both_tables_agree(tmp_path):
    source = _ember(
        tmp_path,
        [
            "Atlantis,ATL,2024,Country or economy,Total generation,True,100,300",
            "Atlantis,ATL,2024,Country or economy,Coal,False,25,900",
            "Atlantis,ATL,2024,Country or economy,Wind,False,75,12",
            # A later year with no intensity for all generation is not used.
            "Atlantis,ATL,2025,Country or economy,Total generation,True,100,",
            "Atlantis,ATL,2025,Country or economy,Coal,False,10,900",
            "Borduria,BOR,2025,Country or economy,Total generation,True,100,50.5",
            "Borduria,BOR,2025,Country or economy,Hydro,False,90,24",
            "Borduria,BOR,2025,Country or economy,Gas,False,10,480",
            # Imports are not generation, aggregates are sums of the others, and a source
            # with no share is left out.
            "Borduria,BOR,2025,Country or economy,Net imports,False,5,0",
            "Borduria,BOR,2025,Country or economy,Fossil,True,10,480",
            "Borduria,BOR,2025,Country or economy,Solar,False,,",
            # The world has no code in the source: it is kept as WLD, after the countries.
            "World,,2025,Region,Total generation,True,100,458.93",
            "World,,2025,Region,Coal,False,33.1,902.8",
            # A region other than the world has no code and is left out.
            "Europe,,2025,Region,Total generation,True,100,280",
        ],
    )
    out = tmp_path / "out"
    assert tables.main([str(source), str(out)]) == 0
    assert _read(out / "carbon_intensity.csv") == [
        {"iso3": "ATL", "area": "Atlantis", "year": "2024", "g_co2e_per_kwh": "300"},
        {"iso3": "BOR", "area": "Borduria", "year": "2025", "g_co2e_per_kwh": "50.5"},
        {"iso3": "WLD", "area": "World", "year": "2025", "g_co2e_per_kwh": "458.93"},
    ]
    mix = _read(out / "generation_mix.csv")
    assert [(r["iso3"], r["year"], r["source"], r["share_percent"]) for r in mix] == [
        ("ATL", "2024", "Coal", "25"),
        ("ATL", "2024", "Wind", "75"),
        ("BOR", "2025", "Gas", "10"),
        ("BOR", "2025", "Hydro", "90"),
        ("WLD", "2025", "Coal", "33.1"),
    ]
    assert mix[0]["g_co2e_per_kwh"] == "900"
    assert b"\r" not in (out / "generation_mix.csv").read_bytes()


def test_the_bundled_tables_agree_with_each_other():
    data = resources.files("training_tracker.store").joinpath("data")
    with data.joinpath("carbon_intensity.csv").open(encoding="utf-8", newline="") as handle:
        totals = {row["iso3"]: row for row in csv.DictReader(handle)}
    with data.joinpath("generation_mix.csv").open(encoding="utf-8", newline="") as handle:
        mix = list(csv.DictReader(handle))
    by_area: dict[str, list[dict[str, str]]] = {}
    for row in mix:
        by_area.setdefault(row["iso3"], []).append(row)
    assert set(by_area) == set(totals)
    for code, rows in by_area.items():
        assert {row["year"] for row in rows} == {totals[code]["year"]}
        share = sum(float(row["share_percent"]) for row in rows)
        # Ember rounds each share, and a few island grids are off by a few points.
        assert 95 < share < 105, (code, share)
    # For a large grid the shares and the per-source intensities give back the total.
    for code in ("WLD", "DEU", "USA", "IND", "GBR"):
        implied = sum(
            float(row["share_percent"]) / 100 * float(row["g_co2e_per_kwh"] or 0)
            for row in by_area[code]
        )
        assert implied == pytest.approx(float(totals[code]["g_co2e_per_kwh"]), rel=0.01)


def test_a_country_becomes_one_path_with_the_code_the_tables_use(tmp_path):
    square = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
    collection = {
        "features": [
            {
                "properties": {"ISO_A3_EH": "ATL", "ADM0_A3": "ATL", "NAME_LONG": "Atlantis"},
                "geometry": {"type": "Polygon", "coordinates": [square]},
            },
            {
                # A disputed code falls back to the other field, and is renamed where the
                # tables use another code for the same place.
                "properties": {"ISO_A3_EH": "-99", "ADM0_A3": "KOS", "NAME_LONG": "Kosovo"},
                "geometry": {
                    "type": "MultiPolygon",
                    "coordinates": [[square], [[[20, 20], [30, 20], [30, 30], [20, 20]]]],
                },
            },
            {
                "properties": {"ISO_A3_EH": "ATA", "ADM0_A3": "ATA", "NAME_LONG": "Antarctica"},
                "geometry": {"type": "Polygon", "coordinates": [square]},
            },
            {
                # Smaller than a tenth of a unit on the picture: nothing to draw.
                "properties": {"ISO_A3_EH": "DOT", "ADM0_A3": "DOT", "NAME_LONG": "Dot"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[5, 5], [5.001, 5], [5.001, 5.001], [5, 5]]],
                },
            },
        ]
    }
    source = tmp_path / "countries.geojson"
    source.write_text(json.dumps(collection), encoding="utf-8")
    out = tmp_path / "worldmap.json"
    assert world_map.main([str(source), str(out)]) == 0
    world = json.loads(out.read_text(encoding="utf-8"))
    assert [c["iso3"] for c in world["countries"]] == ["ATL", "XKX"]
    assert world["width"] == 1000 and world["height"] == pytest.approx(394.4)
    atlantis = world["countries"][0]
    # Longitude 0 is the middle of the picture; latitude 0 is 84 of 142 degrees down.
    assert atlantis["d"].startswith("M500 233.3L527.8 233.3L")
    assert atlantis["d"].endswith("Z") and atlantis["d"].count("M") == 1
    assert world["countries"][1]["d"].count("M") == 2


def test_the_map_in_the_dashboard_is_the_one_the_script_writes():
    path = Path(__file__).resolve().parents[1] / "web" / "src" / "worldmap.json"
    world = json.loads(path.read_text(encoding="utf-8"))
    codes = [country["iso3"] for country in world["countries"]]
    assert len(codes) == len(set(codes)) > 150
    assert {"GBR", "DEU", "USA", "FRA", "NOR", "DNK", "IND", "BRA"} <= set(codes)
    assert "ATA" not in codes
    assert all(
        country["d"].startswith("M") and country["d"].endswith("Z")
        for country in world["countries"]
    )
