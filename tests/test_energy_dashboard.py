"""Cache-only electricity reads and dashboard payloads without an HTTP server."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime

import pytest

from training_tracker import settings
from training_tracker._util import atomic_write_json
from training_tracker.store import RunPaths, RunReader, _daycache, grid, prices, regions

DAY = date(2026, 1, 2)
START = datetime(2026, 1, 2, 12, tzinfo=UTC).timestamp()
RUN_ID = "20260102-120000-abcd"


@pytest.fixture
def electricity_home(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_HOME", str(tmp_path / "store"))
    monkeypatch.delenv("TT_OFFLINE", raising=False)
    monkeypatch.setattr(prices, "fetch_day", lambda *args: pytest.fail("price network called"))
    monkeypatch.setattr(grid, "fetch_day", lambda *args: pytest.fail("grid network called"))
    monkeypatch.setattr(_daycache.time, "sleep", lambda *args: pytest.fail("slept"))
    return tmp_path / "store"


def make_run(home, *, samples=True, run_id=RUN_ID):
    paths = RunPaths(home / "runs" / run_id)
    paths.ensure()
    atomic_write_json(
        paths.run_json, {"schema_version": 1, "id": run_id, "project": "example", "created": START}
    )
    atomic_write_json(
        paths.status_json, {"state": "finished", "started_at": START, "ended_at": START + 10}
    )
    if samples:
        paths.system.write_text(
            "".join(
                json.dumps({"t": START + t, "m": {"gpu/power_w": 100}, "sensor": "fake"}) + "\n"
                for t in range(0, 11, 2)
            ),
            encoding="utf-8",
        )
    return RunReader(paths.root)


def cache_day(home, quantity, source, day, rows, **extra):
    entry = {
        "intervals": rows,
        "provider": "Example provider",
        "source": source,
        "kind": "example",
        "fetched_at": START,
        "complete": False,
        "licence": "example licence",
        **extra,
    }
    path = home / "cache" / quantity / (hashlib.sha256(source.encode()).hexdigest() + ".json")
    atomic_write_json(path, {"source": source, "days": {str(day): entry}})
    return entry


def configure(**values):
    for key, value in values.items():
        settings.set_value(settings.global_config_path(), "energy." + key, value)


@pytest.mark.parametrize(
    "quantity,source,module,rows",
    [
        ("prices", "energinet:DK1", prices, [[START, START + 3600, 0.2, "EUR"]]),
        ("grid", "neso:13", grid, [[START, START + 1800, {"Wind": 1}, 10, "forecast"]]),
    ],
)
def test_cache_only_restores_fetch_and_keeps_cached_days(
    electricity_home, monkeypatch, quantity, source, module, rows
):
    entry = cache_day(electricity_home, quantity, source, DAY, rows)
    calls = []
    monkeypatch.setattr(module, "fetch_day", lambda *args: calls.append(args) or entry)
    with _daycache.cache_only():
        assert module.get_day(source, DAY, refresh=True)["intervals"] == rows
        assert module.get_day(source, date(2026, 1, 3)) is None
        with _daycache.cache_only():
            assert module.get_day(source, DAY)["intervals"] == rows
        assert calls == []
    module.get_day(source, DAY, refresh=True)
    assert len(calls) == 1


def test_cache_only_exception_and_thread_isolation(electricity_home, monkeypatch):
    calls = []
    monkeypatch.setattr(prices, "fetch_day", lambda *a: calls.append(a) or {"intervals": []})
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError), _daycache.cache_only():
            assert prices.get_day("energinet:DK1", DAY) is None
            pool.submit(prices.get_day, "energinet:DK1", DAY).result()
            assert len(calls) == 1
            raise RuntimeError("example")
    prices.get_day("energinet:DK2", DAY)
    assert len(calls) == 2


def test_direct_request_cannot_escape_cache_only(electricity_home):
    with _daycache.cache_only(), pytest.raises(ValueError):
        _daycache.request("https://example.invalid", opener=lambda *a, **k: pytest.fail("opened"))


def test_energy_payload_yearly_no_samples_and_run_region(electricity_home):
    from training_tracker.server.app import energy_payload

    configure(region="GBR/13", live=True, price_source="energinet:DK1")
    reader = make_run(electricity_home)
    atomic_write_json(reader.paths.grid_json, regions.snapshot({"region": "DEU"}, START))
    data = energy_payload(reader)
    assert data["account"]["grid"]["region"]["code"] == "DEU"
    assert data["account"]["gpu_energy_kwh"] == pytest.approx(1000 / 3600000)
    assert data["account"]["statements"]["measured"]
    assert data["account"]["cost"] is None
    assert data["curve"] is None
    reader.paths.system.unlink()
    data = energy_payload(reader)
    assert not data["account"]["measured"]
    assert data["account"]["reason"]
    assert data["curve"] is None


def test_energy_curve_cached_only_clipped_and_live_fallback(electricity_home):
    from training_tracker.server.app import energy_payload

    configure(region="GBR/13", live=True, price_source="energinet:DK1")
    reader = make_run(electricity_home)
    cache_day(
        electricity_home,
        "prices",
        "energinet:DK1",
        DAY,
        [[START - 7200, START + 7200, -0.2, "EUR"]],
    )
    cache_day(
        electricity_home,
        "grid",
        "neso:13",
        DAY,
        [[START, START + 6, {"Wind": 1}, 10, "forecast"]],
        attribution="Example attribution",
    )
    result = energy_payload(reader)
    assert result["curve"]["run"] == [START, START + 10]
    assert result["curve"]["price"]["intervals"] == [[START - 3600, START + 3610, -0.2]]
    assert result["curve"]["price"]["currency"] == "EUR"
    assert result["curve"]["mix"]["intervals"] == [[START, START + 6, {"Wind": 1}, 10]]
    assert result["account"]["grid"]["mix"]["live_fraction"] == pytest.approx(0.6)
    assert result["account"]["cost"] < 0
    sentence = result["account"]["mix_description"]
    assert sentence.startswith("Live mix from NESO Carbon Intensity API for 2026-01-02")
    assert (
        "60% of this run's energy fell in a published interval, and the rest uses the yearly"
        in (sentence)
    )
    assert "intervals: 1 forecast" in sentence


def test_energy_curve_at_most_three_days(electricity_home):
    from training_tracker.server.app import energy_payload

    configure(price_source="energinet:DK1")
    reader = make_run(electricity_home)
    reader.paths.system.write_text(
        "".join(
            json.dumps({"t": START + t, "m": {"gpu/power_w": 1}}) + "\n"
            for t in (0, 2, 5 * 86400, 5 * 86400 + 2)
        ),
        encoding="utf-8",
    )
    cache_day(electricity_home, "prices", "energinet:DK1", DAY, [[START, START + 3600, 1, "EUR"]])
    curve = energy_payload(reader)["curve"]
    assert curve["window"][1] - curve["window"][0] == 3 * 86400
    assert curve["run"][1] == START + 5 * 86400 + 2


def test_region_catalogue_and_cached_today(electricity_home):
    from training_tracker.server.app import region_catalogue, region_payload

    configure(region="GBR/13", live=True)
    result = region_catalogue(False)
    assert result["current"] == {"code": "GBR/13", "name": "London", "level": "zone"}
    assert result["live"] and not result["actions"]
    assert result["countries"] == sorted(result["countries"], key=lambda n: n["name"])
    assert {n["code"] for n in result["countries"]} == {
        n["code"] for n in regions.search("") if n["level"] != "zone"
    }
    for country in result["countries"]:
        assert sum(country["shares"].values()) == pytest.approx(1)
        assert "d" not in country
    assert region_payload("GBR/13")["today"] is None
    today = datetime.now(UTC).date()
    cache_day(
        electricity_home,
        "grid",
        "neso:13",
        today,
        [
            [START, START + 10, {"Gas": 1}, 100, "forecast"],
            [START + 10, START + 40, {"Wind": 1}, 20, "forecast"],
        ],
    )
    detail = region_payload("GBR/13")
    assert detail["today"]["mean"] == {"Gas": 0.25, "Wind": 0.75}
    assert detail["today"]["g_co2e_per_kwh"] == pytest.approx(40)
    assert detail["today"]["kind"] == ["forecast"]
    assert "energy.live true fetches" in detail["description"]
    assert detail["yearly"]["sources"] and detail["provenance"]
    with pytest.raises(ValueError, match="close matches"):
        region_payload("missing-region")


def test_energy_setting_handler_validates_before_writing(electricity_home):
    from fastapi import HTTPException

    from training_tracker.server.app import create_app

    app = create_app(electricity_home, allow_actions=True)
    handler = next(r.endpoint for r in app.routes if r.path == "/api/settings/energy")
    configure(other_watts=42)
    before = settings.global_config_path().read_bytes()
    for body in (
        {"region": "missing", "live": True},
        {"region": "DEU", "live": "yes"},
        {"region": False},
        [],
        {"other": 1},
    ):
        with pytest.raises(HTTPException) as exc:
            handler(body)
        assert exc.value.status_code == 400
        assert settings.global_config_path().read_bytes() == before
    result = handler({"region": "Germany", "live": True})
    assert result["current"]["code"] == "DEU" and result["live"]
    assert settings.load(quiet=True).section("energy")["other_watts"] == 42
    assert handler({"region": ""})["current"] is None
    assert handler({"live": False})["live"] is False
    app.state.indexer.close()
    app = create_app(electricity_home)
    handler = next(r.endpoint for r in app.routes if r.path == "/api/settings/energy")
    with pytest.raises(HTTPException) as exc:
        handler({"region": "GBR/13"})
    assert exc.value.status_code == 403
    app.state.indexer.close()


def test_required_cache_only_miss_and_no_files(electricity_home):
    with _daycache.cache_only(), pytest.raises(ValueError, match="cache-only"):
        prices.get_day("energinet:DK1", DAY, required=True)
    assert not electricity_home.exists()


def test_compare_handler_and_other_reads_never_fetch(electricity_home):
    from training_tracker.server.app import create_app

    configure(region="GBR/13", live=True, price_source="energinet:DK1")
    make_run(electricity_home)
    make_run(electricity_home, run_id="20260102-120001-abce")
    app = create_app(electricity_home)
    routes = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}
    assert len(routes["/api/compare"](RUN_ID + ",20260102-120001-abce")["energy"]) == 2
    assert routes["/api/runs/{run_id}"](RUN_ID)["run"]["id"] == RUN_ID
    assert routes["/api/runs/{run_id}/energy"](RUN_ID)["curve"] is None
    assert routes["/api/regions"]()["countries"]
    assert routes["/api/regions/{code:path}"]("GBR/13")["today"] is None
    app.state.indexer.close()
