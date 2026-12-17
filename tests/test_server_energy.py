"""Electricity API integration tests; TestClient needs loopback-capable execution."""

from __future__ import annotations

import pytest
from test_energy_dashboard import RUN_ID, configure, make_run

from training_tracker import settings
from training_tracker._util import atomic_write_json
from training_tracker.server.app import create_app

fastapi_testclient = pytest.importorskip("fastapi.testclient")


@pytest.fixture
def energy_store(tmp_path, monkeypatch):
    from training_tracker.store import grid, prices

    home = tmp_path / "store"
    monkeypatch.setenv("TT_HOME", str(home))
    monkeypatch.delenv("TT_OFFLINE", raising=False)
    monkeypatch.setattr(grid, "fetch_day", lambda *a: pytest.fail("grid network called"))
    monkeypatch.setattr(prices, "fetch_day", lambda *a: pytest.fail("price network called"))
    configure(region="GBR/13", live=True, price_source="energinet:DK1")
    make_run(home)
    make_run(home, run_id="20260102-120001-abce")
    return home


def test_energy_reads_never_fetch_and_unknowns_are_404(energy_store):
    with fastapi_testclient.TestClient(
        create_app(energy_store), base_url="http://127.0.0.1"
    ) as client:
        response = client.get(f"/api/runs/{RUN_ID}/energy")
        assert response.status_code == 200
        data = response.json()
        assert set(data) == {"account", "settings", "curve"}
        assert data["account"]["measured"]
        assert data["account"]["cost"] is None
        assert data["curve"] is None
        regions = client.get("/api/regions").json()
        assert set(regions) == {"current", "live", "actions", "countries"}
        assert regions["current"]["code"] == "GBR/13"
        assert not regions["actions"]
        detail = client.get("/api/regions/GBR/13").json()
        assert detail["region"]["path"][-1]["code"] == "GBR/13"
        assert detail["yearly"]["sources"]
        assert detail["provenance"] and detail["today"] is None
        assert "energy.live true fetches" in detail["description"]
        assert client.get("/api/runs/20260102-120009-zzzz/energy").status_code == 404
        response = client.get("/api/regions/missing-region")
        assert response.status_code == 404
        assert "close matches" in response.json()["detail"]
        response = client.get(f"/api/compare?runs={RUN_ID},20260102-120001-abce")
        assert response.status_code == 200
        assert len(response.json()["energy"]) == 2


def test_no_samples_has_reason_and_no_curve(energy_store):
    reader = make_run(energy_store, samples=False, run_id="20260102-120002-abcf")
    with fastapi_testclient.TestClient(
        create_app(energy_store), base_url="http://127.0.0.1"
    ) as client:
        data = client.get(f"/api/runs/{reader.id}/energy").json()
        assert not data["account"]["measured"]
        assert data["account"]["reason"]
        assert data["curve"] is None


@pytest.mark.parametrize("sessions", [{"x": {}}, [1]], ids=["object", "number"])
def test_a_run_whose_sessions_are_of_the_wrong_shape_has_an_account(energy_store, sessions):
    """A bundle can hold anything there: the route answers, and cannot tell what the run used."""
    reader = make_run(energy_store, run_id="20260102-120003-abcg")
    atomic_write_json(reader.paths.provenance_json, {"backend_sessions": sessions})
    with fastapi_testclient.TestClient(
        create_app(energy_store), base_url="http://127.0.0.1"
    ) as client:
        response = client.get(f"/api/runs/{reader.id}/energy")
    assert response.status_code == 200
    assert response.json()["account"]["used_gpu"] is None


def test_machine_setting_requires_actions(energy_store):
    before = settings.global_config_path().read_bytes()
    with fastapi_testclient.TestClient(
        create_app(energy_store), base_url="http://127.0.0.1"
    ) as client:
        response = client.put("/api/settings/energy", json={"region": "DEU", "live": False})
        assert response.status_code == 403
        assert "tt region set" in response.json()["detail"]
        assert "tt config set energy.live" in response.json()["detail"]
    assert settings.global_config_path().read_bytes() == before


def test_actions_write_only_requested_global_settings(energy_store, tmp_path):
    config = settings.global_config_path()
    original = config.read_text(encoding="utf-8")
    config.write_text(original + "\n# preserve this comment\n", encoding="utf-8")
    configure(other_watts=42)
    files_before = {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()}
    with fastapi_testclient.TestClient(
        create_app(energy_store, allow_actions=True), base_url="http://127.0.0.1"
    ) as client:
        response = client.put("/api/settings/energy", json={"region": "Germany", "live": False})
        assert response.status_code == 200
        assert response.json()["current"]["code"] == "DEU"
        assert response.json()["live"] is False and response.json()["actions"] is True
        cfg = settings.load(quiet=True).section("energy")
        assert cfg["region"] == "DEU" and cfg["other_watts"] == 42
        assert "# preserve this comment" in config.read_text(encoding="utf-8")
        assert client.put("/api/settings/energy", json={"region": ""}).json()["current"] is None
        assert client.put("/api/settings/energy", json={"live": True}).json()["live"]
        assert settings.load(quiet=True).section("energy")["region"] == ""
        assert client.put("/api/settings/energy", json={}).status_code == 200
    # Indexer files are expected; no run, cache or other settings file may be added.
    files_after = {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()}
    assert all("index" in str(p) for p in files_after - files_before)


@pytest.mark.parametrize(
    "body",
    [{"live": "yes"}, {"region": 2}, {"unknown": True}, [], {"region": "missing", "live": True}],
)
def test_invalid_write_changes_nothing(energy_store, body):
    config = settings.global_config_path()
    before = config.read_bytes()
    with fastapi_testclient.TestClient(
        create_app(energy_store, allow_actions=True), base_url="http://127.0.0.1"
    ) as client:
        assert client.put("/api/settings/energy", json=body).status_code == 400
    assert config.read_bytes() == before


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://example.invalid"},
        {"Host": "example.invalid"},
        {"Sec-Fetch-Site": "cross-site"},
    ],
)
def test_energy_write_obeys_origin_and_host_checks(energy_store, headers):
    before = settings.global_config_path().read_bytes()
    with fastapi_testclient.TestClient(
        create_app(energy_store, allow_actions=True), base_url="http://127.0.0.1"
    ) as client:
        assert (
            client.put("/api/settings/energy", json={"region": "DEU"}, headers=headers).status_code
            == 403
        )
    assert settings.global_config_path().read_bytes() == before
