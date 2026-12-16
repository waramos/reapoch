"""Live generation uses recorded response shapes and no external connections."""

import hashlib
import io
import json
from datetime import UTC, date, datetime
from urllib.error import HTTPError

import pytest
from test_energy import _write_run
from test_regions import configure, fake_capture  # noqa: F401, F811

from training_tracker import settings
from training_tracker.launcher.cli import main
from training_tracker.store import _daycache, grid, prices, regions
from training_tracker.store.energy import energy_account

DAY = date(2026, 11, 18)
START = datetime(2026, 11, 18, tzinfo=UTC).timestamp()


@pytest.fixture(scope="session")
def hardware_cache(tmp_path_factory):
    path = tmp_path_factory.mktemp("fake-hardware") / "hardware.json"
    path.write_text("{}", encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        pytest.fail("unstubbed network request")

    monkeypatch.setattr(grid, "urlopen", refuse)
    monkeypatch.setattr(prices, "urlopen", refuse)
    monkeypatch.delenv("TT_OFFLINE", raising=False)
    monkeypatch.setattr(grid.time, "time", lambda: START + 3600)


def network(monkeypatch, *answers):
    calls = []
    bodies = iter(answers)

    def open_fake(request, timeout):
        assert timeout == 20
        assert request.get_header("User-agent") == _daycache.USER_AGENT
        calls.append(request.full_url)
        answer = next(bodies)
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(answer)

    monkeypatch.setattr(grid, "urlopen", open_fake)
    return calls


def encoded(value):
    return json.dumps(value).encode()


def neso_record(start="2026-11-18T00:00Z", end="2026-11-18T00:30Z", **intensity):
    return {
        "from": start,
        "to": end,
        "intensity": intensity,
        "generationmix": [
            {"fuel": f, "perc": v}
            for f, v in zip(
                ("biomass", "coal", "gas", "hydro", "nuclear", "solar", "wind", "imports", "other"),
                (5, -1, 20, 5, 10, 0, 40, 15, 5),
                strict=True,
            )
        ],
    }


@pytest.mark.parametrize("as_list", [False, True])
def test_regional_shapes_mapping_and_forecast(monkeypatch, as_list):
    records = [
        neso_record("2026-11-17T23:30Z", "2026-11-18T00:00Z", forecast=1),
        neso_record(forecast=219),
    ]
    data = {"regionid": 13, "data": records}
    calls = network(monkeypatch, encoded({"data": [data] if as_list else data}))
    entry = grid.fetch_day("neso:13", DAY)
    assert len(entry["intervals"]) == 1
    row = entry["intervals"][0]
    assert row[:2] == [START, START + 1800]
    assert row[2] == {
        "Bioenergy": 0.05,
        "Coal": 0,
        "Gas": 0.2,
        "Hydro": 0.05,
        "Nuclear": 0.1,
        "Solar": 0,
        "Wind": 0.4,
        "Imports": 0.15,
        "Other": 0.05,
    }
    assert row[3:] == [219, "forecast"]
    assert calls[0].endswith("/regionid/13")
    assert entry["scope"] == "operational"


def test_national_actual_else_forecast_and_boundary(monkeypatch):
    fuel = [neso_record(), neso_record("2026-11-18T00:30Z", "2026-11-18T01:00Z")]
    intensity = [
        dict(fuel[0], intensity={"actual": 92, "forecast": 86}),
        dict(fuel[1], intensity={"actual": None, "forecast": 100}),
    ]
    calls = network(monkeypatch, encoded({"data": fuel}), encoded({"data": intensity}))
    entry = grid.fetch_day("neso:18", DAY)
    assert [r[3:] for r in entry["intervals"]] == [[92, "actual"], [100, "forecast"]]
    assert "/generation/" in calls[0] and "/intensity/date/" in calls[1]
    assert entry["basis"] == "consumption, modelled by the provider"


CHART_NAMES = {
    "Hydro pumped storage consumption": None,
    "Cross border electricity trading": None,
    "Hydro Run-of-River": "Hydro",
    "Biomass": "Bioenergy",
    "Fossil brown coal / lignite": "Coal",
    "Fossil hard coal": "Coal",
    "Fossil oil": "Other fossil",
    "Fossil coal-derived gas": "Gas",
    "Fossil gas": "Gas",
    "Geothermal": "Other renewables",
    "Hydro water reservoir": "Hydro",
    "Hydro pumped storage": None,
    "Others": "Other",
    "Waste": "Other fossil",
    "Wind offshore": "Wind",
    "Wind onshore": "Wind",
    "Solar": "Solar",
    "Load": None,
    "Residual load": None,
    "Renewable share of load": None,
    "Nuclear": "Nuclear",
    "Unknown generation": "Other",
    "Imports": None,
    "Exports": None,
    "Wind forecast": None,
}


@pytest.mark.parametrize("name,expected", CHART_NAMES.items())
def test_charts_every_mapping(name, expected):
    assert grid._charts_source(name) == expected


def charts(count=2):
    return encoded(
        {
            "unix_seconds": [START + i * 900 for i in range(count)],
            "production_types": [{"name": "Solar", "data": [100] * count}],
            "license_info": "provider's licence",
        }
    )


def test_charts_null_negative_unknown_and_local_bounds(monkeypatch):
    calls = network(
        monkeypatch,
        encoded(
            {
                "unix_seconds": [START - 900, START, START + 900],
                "production_types": [
                    {"name": n, "data": d}
                    for n, d in [
                        ("Solar", [2, -2, None]),
                        ("Wind offshore", [2, 10, 20]),
                        ("Unseen", [2, 10, 0]),
                        ("Load", [999, 999, 999]),
                    ]
                ],
            }
        ),
    )
    entry = grid.fetch_day("energy-charts:de", DAY)
    assert entry["intervals"][0][2] == {"Solar": 0, "Wind": 0.5, "Other": 0.5}
    assert entry["intervals"][1][2] == {"Wind": 1, "Other": 0}
    assert entry["other_names"] == ["Unseen"]
    assert "start=2026-11-18&end=2026-11-19" in calls[0]
    assert entry["intervals"][0][3] is None


def test_caiso_mapping_intensity_and_current_files(monkeypatch):
    monkeypatch.setattr(grid.time, "time", lambda: START + 12 * 3600)
    names = [
        "Solar",
        "Wind",
        "Geothermal",
        "Biomass",
        "Biogas",
        "Small hydro",
        "Coal",
        "Nuclear",
        "Natural Gas",
        "Large Hydro",
        "Batteries",
        "Imports",
        "Other",
    ]
    fuel = ("Time," + ",".join(names) + "\n16:00,-66,20,10,5,5,5,-5,10,20,5,-761,10,10\n").encode()
    co2 = (
        b"Time,Biogas CO2,Biomass CO2,Natural Gas CO2,Coal CO2,Imports CO2,Geothermal CO2\n"
        b"16:00,1,2,3,-4,4,0\n"
    )
    calls = network(monkeypatch, fuel, co2, b"Time,Solar\n", b"Time,Coal CO2\n")
    entry = grid.fetch_day("caiso:", DAY)
    row = entry["intervals"][0]
    assert row[0] == START
    assert row[2] == {
        "Solar": 0,
        "Wind": 0.2,
        "Other renewables": 0.1,
        "Bioenergy": 0.1,
        "Hydro": 0.1,
        "Coal": 0,
        "Nuclear": 0.1,
        "Gas": 0.2,
        "Imports": 0.1,
        "Other": 0.1,
    }
    assert row[3] == 100
    info = grid.interval_intensity(row, regions.resolve("USA/CAISO-NP15"))
    assert info["by_source"]["Gas"] == 150
    assert info["by_source"]["Bioenergy"] == 300
    assert info["by_source"]["Wind"] == 0
    assert sum(row[2][source] * rate for source, rate in info["by_source"].items()) == 100
    assert "history/20261117/" in calls[0]
    assert "/current/" in calls[2]


@pytest.mark.parametrize(
    "day,times,hours",
    [
        (date(2026, 3, 8), ["01:55", "03:00"], [9 + 55 / 60, 10]),
        (date(2026, 11, 1), ["01:00", "01:00", "02:00"], [8, 9, 10]),
    ],
)
def test_pacific_clock_changes(day, times, hours):
    rows = grid._pacific_rows(day, ("Time,Solar\n" + "".join(t + ",1\n" for t in times)).encode())
    midnight = datetime.combine(day, datetime.min.time(), UTC).timestamp()
    assert [(stamp - midnight) / 3600 for stamp, _ in rows] == pytest.approx(hours)


def test_nyiso_mapping_end_time_and_missing_file(monkeypatch):
    names = [
        "Dual Fuel",
        "Natural Gas",
        "Nuclear",
        "Other Fossil Fuels",
        "Other Renewables",
        "Wind",
        "Hydro",
    ]
    body = "Time Stamp,Time Zone,Fuel Category,Gen MW\n" + "".join(
        f"11/17/2026 19:05:00,EST,{name},{-1 if name == 'Wind' else 10}\n" for name in names
    )
    missing = HTTPError("https://example.invalid", 404, "not published", {}, None)
    calls = network(monkeypatch, body.encode(), missing)
    entry = grid.fetch_day("nyiso:", DAY)
    row = entry["intervals"][0]
    assert row[:2] == [START, START + 300]
    assert row[2]["Gas"] == pytest.approx(1 / 3)
    assert set(row[2]) == {"Gas", "Nuclear", "Other fossil", "Other renewables", "Wind", "Hydro"}
    assert row[2]["Wind"] == 0 and row[3] is None
    assert "Dual Fuel" in entry["note"]
    assert len(calls) == 2


@pytest.mark.parametrize(
    "local,zone,utc",
    [
        ("03/08/2026 01:55:00", "EST", "2026-03-08T06:55Z"),
        ("03/08/2026 03:00:00", "EDT", "2026-03-08T07:00Z"),
        ("11/01/2026 01:00:00", "EDT", "2026-11-01T05:00Z"),
        ("11/01/2026 01:00:00", "EST", "2026-11-01T06:00Z"),
    ],
)
def test_eastern_column_on_clock_changes(local, zone, utc):
    body = f"Time Stamp,Time Zone,Fuel Category,Gen MW\n{local},{zone},Hydro,10\n".encode()
    rows, _ = grid._nyiso([(DAY, "fuel", body)])
    assert rows[0][1] == grid._timestamp(utc)


@pytest.mark.parametrize(
    "source",
    [
        "neso:0",
        "neso:19",
        "neso:../1",
        "energy-charts:DE",
        "energy-charts:zz",
        "caiso:x",
        "nyiso:WEST",
        "other:",
    ],
)
def test_validate_before_network(source):
    with pytest.raises(ValueError, match="providers:"):
        grid.fetch_day(source, DAY)


@pytest.mark.parametrize(
    "source,answers", [("nyiso:", 2), ("caiso:", 4), ("neso:13", 1), ("energy-charts:de", 1)]
)
def test_missing_day_is_no_data(monkeypatch, source, answers):
    missing = HTTPError("https://example.invalid", 404, "not published", {}, None)
    network(monkeypatch, *([missing] * answers))
    with pytest.raises(ValueError, match="no grid data"):
        grid.fetch_day(source, DAY)


def test_short_caiso_non_csv_is_no_data(monkeypatch):
    network(monkeypatch, *([b"<html>not available</html>"] * 4))
    with pytest.raises(ValueError, match="no grid data"):
        grid.fetch_day("caiso:", DAY)


def test_shared_request_bounds_and_retry(monkeypatch):
    error = HTTPError("https://example.invalid", 429, "limited", {"Retry-After": "2"}, None)
    sleeps = []
    monkeypatch.setattr(grid.time, "sleep", sleeps.append)
    calls = network(monkeypatch, error, charts())
    assert grid.fetch_day("energy-charts:de", DAY)["intervals"]
    assert sleeps == [2] and len(calls) == 2
    network(monkeypatch, b"x" * (_daycache.MAX_RESPONSE + 1))
    with pytest.raises(ValueError, match="2 MB"):
        grid.fetch_day("energy-charts:de", DAY)
    error.headers["Retry-After"] = "120"
    network(monkeypatch, error)
    with pytest.raises(ValueError, match="asked for 120 s"):
        grid.fetch_day("energy-charts:de", DAY)
    assert sleeps == [2]


def test_cache_complete_partial_failed_offline_and_provenance(store, monkeypatch):
    calls = network(monkeypatch, TimeoutError("timeout"), charts(), charts(96))
    source = "energy-charts:de"
    assert grid.get_day(source, DAY) is None
    monkeypatch.setattr(grid.time, "time", lambda: START + 7199)
    assert grid.get_day(source, DAY) is None
    assert len(calls) == 1
    monkeypatch.setattr(grid.time, "time", lambda: START + 7201)
    first = grid.get_day(source, DAY)
    assert not first["complete"] and not first["cached"]
    monkeypatch.setattr(grid.time, "time", lambda: START + 7201 + 21599)
    assert grid.get_day(source, DAY)["cached"]
    assert len(calls) == 2
    monkeypatch.setattr(grid.time, "time", lambda: START + 7201 + 21601)
    assert grid.get_day(source, DAY)["complete"]
    assert grid.get_day(source, DAY, refresh=True)["cached"]
    assert len(calls) == 3
    monkeypatch.setenv("TT_OFFLINE", "1")
    assert grid.get_day(source, DAY, refresh=True)["complete"]
    assert grid.get_day(source, date(2026, 11, 19)) is None
    with pytest.raises(ValueError, match="TT_OFFLINE"):
        grid.get_day(source, date(2026, 11, 19), required=True)
    path = next((store / "cache" / "grid").glob("*.json"))
    assert path.name == hashlib.sha256(source.encode()).hexdigest() + ".json"
    provenance = grid.day_provenance(first, str(DAY))
    assert "?" not in provenance["addresses"][0]


def test_settled_partial_and_empty_day_retry(store, monkeypatch):
    late = START + 86400 + 36 * 3600 + 1
    monkeypatch.setattr(grid.time, "time", lambda: late)
    calls = network(
        monkeypatch, charts(), encoded({"data": {"data": []}}), encoded({"data": {"data": []}})
    )
    assert grid.get_day("energy-charts:de", DAY)
    assert grid.get_day("neso:13", DAY) is None
    monkeypatch.setattr(grid.time, "time", lambda: late + 86399)
    assert grid.get_day("energy-charts:de", DAY)
    assert grid.get_day("neso:13", DAY) is None
    assert len(calls) == 2
    monkeypatch.setattr(grid.time, "time", lambda: late + 86401)
    assert grid.get_day("neso:13", DAY) is None
    assert len(calls) == 3


def test_offline_empty_and_busy_cache_do_not_request(store, monkeypatch):
    monkeypatch.setenv("TT_OFFLINE", "yes")
    assert grid.get_day("neso:13", DAY, refresh=True) is None
    assert not (store / "cache" / "grid").exists()
    monkeypatch.delenv("TT_OFFLINE")
    monkeypatch.setattr(_daycache, "_try_lock", lambda fd: False)
    # Pass the lock explicitly because its default is bound at definition time.
    assert (
        _daycache.get_day(
            "neso:13",
            DAY,
            directory=grid.grid_dir,
            providers=grid.PROVIDERS,
            validate=grid.source_parts,
            fetch=grid.fetch_day,
            lock=lambda fd: False,
        )
        is None
    )


def entry(rows):
    return {
        "intervals": rows,
        "fetched_at": START,
        "provider": "NESO Carbon Intensity API",
        "complete": False,
        "basis": "consumption, modelled by the provider",
        "scope": "operational",
        "attribution": "Source: NESO Carbon Intensity API, CC BY 4.0",
        "addresses": ["https://api.carbonintensity.org.uk/regional/intensity/day"],
        "cached": True,
    }


def test_interval_arithmetic_weighted_power_and_fallback(monkeypatch):
    rows = [
        [START, START + 2, {"Wind": 1}, 10, "actual"],
        [START + 2, START + 4, {"Gas": 1}, 100, "forecast"],
    ]
    monkeypatch.setattr(grid, "get_day", lambda *a, **kw: entry(rows))
    plan = regions.resolve("GBR/13")
    pieces = [(START, START + 4, 100, 300)]
    result = grid.account(plan, 800 / 3_600_000, "configuration", True, None, pieces)
    by_source = {r["source"]: r for r in result["by_source"]}
    assert by_source["Wind"]["kwh"] == pytest.approx(300 / 3_600_000)
    assert by_source["Gas"]["kwh"] == pytest.approx(500 / 3_600_000)
    assert all(r["g_co2e"] is None for r in by_source.values())
    assert result["emissions"]["g_co2e_per_kwh"] == pytest.approx(66.25)
    assert result["mix"]["live_fraction"] == 1
    assert result["emissions"]["intervals"] == {"actual": 1, "forecast": 1, "estimated": 0}
    assert result["yearly"]["mix"]["status"] == "yearly"
    pieces = [(START, START + 6, 100, 100)]
    result = grid.account(plan, 600 / 3_600_000, "configuration", True, None, pieces)
    annual = result["yearly"]["emissions"]["g_co2e_per_kwh"]
    assert result["mix"]["status"] == "live and yearly"
    assert result["mix"]["live_fraction"] == pytest.approx(2 / 3)
    assert result["emissions"]["g_co2e_per_kwh"] == pytest.approx((10 + 100 + annual) / 3)
    assert result["emissions"]["scope"] == "life-cycle + operational"
    assert sum(r["kwh"] for r in result["by_source"]) == pytest.approx(600 / 3_600_000)
    assert "For comparison" in grid.describe(result)


def test_live_stretches_are_split_at_each_interval_they_cross(monkeypatch):
    """Rows of uneven length on two days, an hour without one, and stretches across all."""
    names = ["Wind", "Gas", "Solar", "Hydro", "Nuclear", "Coal"]

    def rows(first, gap):
        out = []
        for hour in range(24):
            a = first + hour * 3600
            if hour != gap:
                out.append([a, a + 900, {names[2 * hour % 6]: 1}, 100, "actual"])
                out.append([a + 900, a + 3600, {names[(2 * hour + 1) % 6]: 1}, 200, "forecast"])
        return out

    days = {DAY: rows(START, gap=10), date(2026, 11, 19): rows(START + 86400, gap=None)}
    monkeypatch.setattr(grid, "get_day", lambda source, day: entry(days[day]))
    begin, end, watts = START + 8 * 3600, START + 26 * 3600, 3600
    pieces = [(a, min(a + 5000, end), watts, watts) for a in range(int(begin), int(end), 5000)]
    plan = regions.resolve("GBR/13")
    kwh_per_second = watts / 3_600_000
    result = grid.account(plan, (end - begin) * kwh_per_second, "configuration", True, None, pieces)

    live = {name: 0.0 for name in names}
    grams = 0.0
    for row in days[DAY] + days[date(2026, 11, 19)]:
        overlap = max(0.0, min(row[1], end) - max(row[0], begin)) * kwh_per_second
        live[next(iter(row[2]))] += overlap
        grams += overlap * row[3]
    gap = 3600 * kwh_per_second
    yearly = {r["source"]: r["share"] for r in result["yearly"]["by_source"]}
    by_source = {r["source"]: r["kwh"] for r in result["by_source"]}
    for name in names:
        assert by_source[name] == pytest.approx(live[name] + gap * yearly.get(name, 0.0))
    annual = result["yearly"]["emissions"]["g_co2e_per_kwh"]
    assert result["emissions"]["g_co2e"] == pytest.approx(grams + gap * annual)
    assert result["mix"]["live_fraction"] == pytest.approx(17 / 18)


def test_estimation_world_source_fallback_and_unknown_origins(monkeypatch):
    original = grid.yearly_mix

    def mix(code):
        result = original(code)
        if code == "DEU":
            result["sources"] = [r for r in result["sources"] if r["source"] != "Wind"]
        return result

    monkeypatch.setattr(grid, "yearly_mix", mix)
    plan = regions.resolve("DEU")
    row = [START, START + 900, {"Wind": 0.2, "Gas": 0.3, "Imports": 0.4, "Other": 0.1}, None, None]
    result = grid.interval_intensity(row, plan)
    world = {r["source"]: r["g_co2e_per_kwh"] for r in original("WLD")["sources"]}
    country = {r["source"]: r["g_co2e_per_kwh"] for r in original("DEU")["sources"]}
    total = plan["carbon"]["yearly"]["g_co2e_per_kwh"]
    assert result["g_co2e_per_kwh"] == pytest.approx(
        0.2 * world["Wind"] + 0.3 * country["Gas"] + 0.5 * total
    )
    assert result["method"] == grid.ESTIMATED and result["scope"] == "life-cycle"


@pytest.mark.parametrize(
    "coverage,entered,label",
    [
        (1, 7, "entered"),
        (1, None, "live"),
        (0.5, None, "live"),
        (0.4, None, "table"),
        (0, None, "table"),
    ],
)
def test_top_level_precedence(store, monkeypatch, coverage, entered, label):
    reader = _write_run(
        store, "live-run", [{"t": START + t, "m": {"gpu/power_w": 100}} for t in (0, 10)]
    )
    rows = [[START, START + coverage * 10, {"Wind": 1}, 20, "forecast"]] if coverage else []
    monkeypatch.setattr(grid, "get_day", lambda *a, **kw: entry(rows) if rows else None)
    result = energy_account(reader, region="GBR/13", live=True, g_co2e_per_kwh=entered)
    assert result["labels"]["carbon_intensity"] == label
    if entered is not None:
        assert result["g_co2e_per_kwh"] == entered
    elif label == "live":
        assert result["g_co2e_per_kwh"] == result["grid"]["emissions"]["g_co2e_per_kwh"]
    else:
        assert result["g_co2e_per_kwh"] == result["table"]["g_co2e_per_kwh"]
    assert "_grid_samples" not in result["gpu"]


def test_live_off_yearly_account_and_no_source(store, monkeypatch):
    def refuse(*args, **kwargs):
        pytest.fail("live-off account touched cache")

    monkeypatch.setattr(grid, "get_day", refuse)
    reader = _write_run(
        store, "off-run", [{"t": START + t, "m": {"gpu/power_w": 100}} for t in (0, 2)]
    )
    result = energy_account(reader, region="GBR/13")
    assert result["grid"]["mix"]["status"] == "yearly"
    assert not result["grid"]["live"]["enabled"]
    assert result["grid"]["by_source"] == result["grid"]["yearly"]["by_source"]
    assert not energy_account(reader, region="WLD", live=True)["grid"]["live"]["enabled"]


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize("live", [False, True])
def test_grid_forms_and_one_call_setting(store, monkeypatch, capsys, as_json, live):
    configure(region="DEU")
    calls = network(monkeypatch, charts()) if live else []
    words = ["grid", "--date", str(DAY), "--region", "DEU"]
    assert main([*words, *(["--live"] if live else []), *(["--json"] if as_json else [])]) == 0
    output = capsys.readouterr()
    if as_json:
        payload = json.loads(output.out)
        assert payload["region"]["code"] == "DEU"
        assert bool(payload["live"]) == live
        if live:
            assert payload["mean"]["scope"] == "life-cycle"
            assert payload["current"] is None
    else:
        assert "Germany" in output.out and "life-cycle" in output.out
        assert "energy.live" in output.out
    assert len(calls) == int(live)
    assert settings.load().get("energy.live") is False


def test_grid_configured_live_today_refresh_cached_and_errors(store, monkeypatch, capsys):
    configure(region="GBR/13", live=True)
    network(monkeypatch, encoded({"data": {"data": [neso_record(forecast=219)]}}))
    assert main(["grid", "--date", str(DAY), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["mean"]["g_co2e_per_kwh"] == 219
    monkeypatch.setenv("TT_OFFLINE", "1")
    assert main(["grid", "--date", str(DAY), "--refresh"]) == 0
    assert "operational" in capsys.readouterr().out
    assert main(["grid", "--date", "2026-11-19", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["kind"] == "error"
    for args in (["--date", "bad"], ["--region", "BAD"]):
        assert main(["grid", *args, "--json"]) == 2
        assert json.loads(capsys.readouterr().out)["error"]["kind"] == "usage"


def test_grid_no_region_and_region_wording(store, capsys):
    assert main(["grid", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["region"] is None
    assert main(["grid"]) == 0
    assert "tt region" in capsys.readouterr().out
    assert main(["region", "show", "GBR/13"]) == 0
    output = capsys.readouterr().out
    assert "energy.live true" in output and "NESO" in output and "six hours" in output


def test_energy_call_flags(store, monkeypatch, capsys):
    configure(region="GBR/13", live=True)
    reader = _write_run(
        store, "flag-run", [{"t": START + t, "m": {"gpu/power_w": 100}} for t in (0, 2)]
    )
    assert main(["energy", reader.id, "--no-live", "--json"]) == 0
    assert not json.loads(capsys.readouterr().out)["runs"][0]["grid"]["live"]["enabled"]
    network(monkeypatch, encoded({"data": {"data": [neso_record(forecast=219)]}}))
    assert main(["energy", reader.id, "--live"]) == 0
    output = capsys.readouterr().out
    assert "live mix from NESO Carbon Intensity API" in output
    assert "intervals: 1 forecast" in output and "operational" in output
    assert "life-cycle: not the same quantity" in output


def test_init_snapshot_from_cache_never_requests(store, fake_capture, monkeypatch):  # noqa: F811
    import training_tracker.sdk.run as sdk
    from training_tracker.sdk.run import init

    monkeypatch.setattr(sdk, "now", lambda: START + 3600)
    monkeypatch.setattr(
        sdk,
        "Sampler",
        lambda *a, **kw: type(
            "Sampler", (), {"start": lambda self, *a: None, "stop": lambda self: None, "peaks": {}}
        )(),
    )
    configure(region="GBR/13", live=True)
    network(monkeypatch, encoded({"data": {"data": [neso_record(forecast=219)]}}))
    grid.get_day("neso:13", DAY)

    def refuse(*args, **kwargs):
        pytest.fail("init fetched live data")

    monkeypatch.setattr(grid, "urlopen", refuse)
    run = init(project="grid-test", argv=[], telemetry_interval=0)
    payload = json.loads(run.paths.grid_json.read_text(encoding="utf-8"))
    assert payload["settings"]["live"] is True
    # The fake clock is at 01:00, outside the cached interval.
    assert "at_start" not in payload["mix"]
    run.finish()
    monkeypatch.setattr(sdk, "now", lambda: START + 60)
    run = init(project="grid-test", argv=[], telemetry_interval=0)
    payload = json.loads(run.paths.grid_json.read_text(encoding="utf-8"))
    assert payload["mix"]["at_start"]["intensity"]["g_co2e_per_kwh"] == 219
    assert payload["mix"]["at_start"]["provenance"]["cached"] is True
    run.finish()


def test_caiso_missing_carbon_is_estimated_life_cycle(monkeypatch):
    missing = HTTPError("https://example.invalid", 404, "not published", {}, None)
    network(monkeypatch, b"Time,Wind\n16:00,100\n", missing, missing, missing)
    row = grid.fetch_day("caiso:", DAY)["intervals"][0]
    assert row[3] is None
    info = grid.interval_intensity(row, regions.resolve("USA/CAISO-NP15"))
    assert info["scope"] == "life-cycle"
    assert info["method"] == grid.ESTIMATED


def test_estimated_source_emissions_and_yearly_comparison_ignore_entered(monkeypatch):
    rows = [[START, START + 900, {"Wind": 0.5, "Gas": 0.5}, None, None]]
    monkeypatch.setattr(grid, "get_day", lambda *a, **kw: entry(rows))
    plan = regions.resolve("DEU")
    pieces = [(START, START + 900, 4000, 4000)]
    account = grid.account(plan, 1, "configuration", True, None, pieces)
    assert sum(r["g_co2e"] for r in account["by_source"]) == account["emissions"]["g_co2e"]
    assert account["emissions"]["intervals"]["estimated"] == 1
    entered = grid.account(plan, 1, "configuration", True, 9999, pieces)
    assert entered["emissions"]["g_co2e"] == 9999
    assert entered["yearly"] == account["yearly"]


def test_offline_account_falls_back_and_fetch_failure_keeps_data(store, monkeypatch):
    reader = _write_run(
        store, "offline-run", [{"t": START + t, "m": {"gpu/power_w": 100}} for t in (0, 2)]
    )
    monkeypatch.setenv("TT_OFFLINE", "true")
    result = energy_account(reader, region="GBR/13", live=True)
    assert result["grid"]["mix"]["status"] == "yearly"
    assert result["grid"]["live"]["enabled"] is False
    monkeypatch.delenv("TT_OFFLINE")
    calls = network(monkeypatch, charts(), TimeoutError("unavailable"))
    first = grid.get_day("energy-charts:de", DAY)
    result = grid.get_day("energy-charts:de", DAY, refresh=True)
    assert result["intervals"] == first["intervals"]
    assert result["error"] == "unavailable" and result["cached"]
    assert len(calls) == 2


def test_grid_default_today_current_and_agent_mode(store, monkeypatch, capsys):
    from training_tracker.launcher import grid_cli

    class Today(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 11, 18, 0, 5, tzinfo=UTC)

    monkeypatch.setattr(grid_cli, "datetime", Today)
    monkeypatch.setattr(grid.time, "time", lambda: START + 300)
    monkeypatch.setenv("TT_AGENT", "1")
    configure(region="DEU", live=True)
    network(monkeypatch, charts())
    assert main(["grid", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["date"] == str(DAY)
    assert result["current"]["shares"] == {"Solar": 1}
    assert result["current"]["method"] == grid.ESTIMATED
    assert result["latest"]["shares"] == {"Solar": 1}
    assert result["latest"]["from"] == START
    assert main(["grid"]) == 0
    text = capsys.readouterr().out
    # One table: the latest interval with its time, the day's mean and the yearly mix.
    assert "latest (00:00)" in text and "mean of the day" in text
    assert "yearly, Germany 2025" in text
    assert "g CO2e per kWh" in text
    # Both figures are life-cycle here, so the comparison says what does differ.
    assert "the difference is the hour, not the method" in text


def test_grid_stands_the_last_published_interval_in_for_now(store, monkeypatch, capsys):
    # A provider publishes an interval after it has ended, so the one that holds this
    # moment is usually missing. The column must not be empty for that.
    monkeypatch.setattr(grid.time, "time", lambda: START + 20 * 3600)
    configure(region="DEU", live=True)
    network(monkeypatch, charts())
    assert main(["grid", "--date", str(DAY), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["current"] is None
    assert result["latest"]["from"] == max(row[0] for row in result["live"]["intervals"])


def test_grid_says_when_no_live_source_covers_the_region(store, capsys):
    configure(region="IND", live=True)
    assert main(["grid"]) == 0
    text = capsys.readouterr().out
    assert "Yearly mix of India (2025), life-cycle:" in text
    assert "No live source covers this region" in text
    assert "Live mix from" not in text


def test_direct_fetch_obeys_offline(monkeypatch):
    monkeypatch.setenv("TT_OFFLINE", "on")
    with pytest.raises(ValueError, match="TT_OFFLINE"):
        grid.fetch_day("energy-charts:de", DAY)


def test_failed_partial_refresh_retries_after_an_hour(store, monkeypatch):
    calls = network(monkeypatch, charts(), TimeoutError("unavailable"), charts(96))
    source = "energy-charts:de"
    assert grid.get_day(source, DAY)
    assert grid.get_day(source, DAY, refresh=True)["error"] == "unavailable"
    monkeypatch.setattr(grid.time, "time", lambda: START + 7199)
    assert not grid.get_day(source, DAY)["complete"]
    assert len(calls) == 2
    monkeypatch.setattr(grid.time, "time", lambda: START + 7201)
    assert grid.get_day(source, DAY)["complete"]
    assert len(calls) == 3


def test_names_seen_from_the_real_service_map_to_the_right_source():
    # Fetched on 2026-11-18 for Norway and France: these two fell through to "Other".
    assert grid._charts_source("Other renewables") == "Other renewables"
    assert grid._charts_source("Battery") is None
    assert grid._charts_source("Battery Consumption") is None
    assert grid._charts_source("Renewable share of generation") is None
    assert grid._charts_source("Hydro water reservoir") == "Hydro"
    assert grid._charts_source("Others") == "Other"
    # Every series name the service gave for the 28 countries it has data for, 2026-11-18.
    seen = {
        "Biomass": "Bioenergy",
        "Cross border electricity trading": None,
        "Fossil brown coal / lignite": "Coal",
        "Fossil coal-derived gas": "Gas",
        "Fossil gas": "Gas",
        "Fossil hard coal": "Coal",
        "Fossil oil": "Other fossil",
        "Fossil oil shale": "Other fossil",
        "Fossil peat": "Other fossil",
        "Geothermal": "Other renewables",
        "Hydro Run-of-River": "Hydro",
        "Hydro pumped storage": None,
        "Hydro pumped storage consumption": None,
        "Load": None,
        "Nuclear": "Nuclear",
        "Residual load": None,
        "Renewable share of load": None,
        "Solar": "Solar",
        "Waste": "Other fossil",
        "Wind offshore": "Wind",
        "Wind onshore": "Wind",
    }
    for name, source in seen.items():
        assert grid._charts_source(name) == source, name


def test_a_stamp_energy_charts_leaves_out_is_a_gap_in_the_mix(monkeypatch):
    kept = [i for i in range(96) if i not in (5, 94)]
    network(
        monkeypatch,
        encoded(
            {
                "unix_seconds": [START + i * 900 for i in kept],
                "production_types": [{"name": "Solar", "data": [100] * len(kept)}],
                "license_info": "provider's licence",
            }
        ),
    )
    entry = grid.fetch_day("energy-charts:de", DAY)
    spans = [tuple(row[:2]) for row in entry["intervals"]]
    assert len(spans) == 94
    assert (START + 4 * 900, START + 5 * 900) in spans
    assert spans[-1] == (START + 95 * 900, START + 96 * 900)
    assert all(b - a == 900 for a, b in spans)


def test_nyiso_rows_off_the_five_minutes_neither_overlap_nor_cross_midnight(monkeypatch):
    def body(*stamps):
        return (
            "Time Stamp,Time Zone,Fuel Category,Gen MW\n"
            + "".join(f"{stamp},EST,Wind,10\n" for stamp in stamps)
        ).encode()

    # 19:00 EST is midnight UTC: the row stamped 19:02 began the day before.
    first = body("11/17/2026 19:02:00", "11/17/2026 19:05:00", "11/17/2026 19:07:30")
    # And the last row of the day ends two minutes into the next one.
    second = body("11/18/2026 18:55:00", "11/18/2026 19:02:00")
    network(monkeypatch, first, second)
    entry = grid.fetch_day("nyiso:", DAY)
    spans = [tuple(row[:2]) for row in entry["intervals"]]
    assert spans == [
        (START, START + 120),
        (START + 120, START + 300),
        (START + 300, START + 450),
        (START + 86400 - 600, START + 86400 - 300),
        (START + 86400 - 180, START + 86400),
    ]


def test_a_mix_that_changes_from_hours_to_quarter_hours_keeps_its_hours(monkeypatch):
    stamps = [START + h * 3600 for h in range(12)]
    stamps += [START + 12 * 3600 + q * 900 for q in range(48)]
    network(
        monkeypatch,
        encoded(
            {
                "unix_seconds": stamps,
                "production_types": [{"name": "Solar", "data": [100] * len(stamps)}],
                "license_info": "provider's licence",
            }
        ),
    )
    entry = grid.fetch_day("energy-charts:de", DAY)
    spans = [tuple(row[:2]) for row in entry["intervals"]]
    assert spans[0] == (START, START + 3600)
    assert spans[12] == (START + 12 * 3600, START + 12 * 3600 + 900)
    assert sum(b - a for a, b in spans) == 86400
