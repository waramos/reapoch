"""Dashboard settings shape, write validation and cross-site protection."""

import json

import pytest

from training_tracker import settings

# The server is an optional part: environments without FastAPI skip these tests.
TestClient = pytest.importorskip("fastapi.testclient").TestClient
from training_tracker.server import app as server  # noqa: E402


@pytest.fixture
def client(store):
    with TestClient(server.create_app(store), base_url="http://127.0.0.1:8765") as client:
        yield client


def test_settings_contract_has_no_machine_details(client, monkeypatch):
    monkeypatch.setattr(server.getpass, "getuser", lambda: "example-user")
    monkeypatch.setattr(server.socket, "gethostname", lambda: "example-host")
    settings.global_config_path().write_text(
        'store = "D:/private/runs"\n"D:/private/example-user" = 1\n'
        '[checkpoints]\nbest_metric = "D:/private/example-host"\n',
        encoding="utf-8",
    )
    payload = client.get("/api/settings").json()
    assert set(payload) == {
        "ui",
        "ui_defaults",
        "overrides",
        "project_ui",
        "palettes",
        "capture",
        "checkpoints",
        "gc",
        "layers",
        "warnings",
        "store_free_bytes",
        "actions",
    }
    assert payload["actions"] is False, "off unless the server was started with --allow-actions"
    assert set(payload["layers"][0]) == {"name", "exists", "tracked", "trusted"}
    text = json.dumps(payload)
    for private in ("D:/", "example-user", "example-host", str(settings.config_dir())):
        assert private not in text
    assert payload["warnings"]


def test_ui_updates_replace_and_reset(client):
    response = client.put("/api/settings/ui", json={"scope": "global", "values": {"theme": "dark"}})
    assert response.status_code == 200
    assert response.json()["ui"]["theme"] == "dark"
    response = client.put("/api/settings/ui", json={"scope": "global", "values": None})
    assert response.json()["ui"]["theme"] == "system"
    response = client.put(
        "/api/settings/ui",
        json={"scope": "project", "project": "toy", "values": {"density": "compact"}},
    )
    assert response.json()["ui"]["density"] == "compact"
    assert client.get("/api/settings").json()["ui"]["density"] == "comfortable"


@pytest.mark.parametrize(
    "body",
    [
        {"scope": "global", "values": {}, "store": "elsewhere"},
        {"scope": "project", "values": {}},
        {"scope": "global", "values": {"accent": "url(bad)", "charts": {"height": 1}}},
        {"scope": "global", "values": {"capture": {"telemetry": False}}},
        {"scope": "global"},
        [],
    ],
)
def test_invalid_update_writes_nothing(client, body):
    response = client.put("/api/settings/ui", json=body)
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert isinstance(detail, list) and detail
    # Each problem is reported once and whole, not split at its own punctuation.
    assert "ignored" not in detail and all(len(item) > 12 for item in detail)
    assert not settings.ui_overrides_path().exists()


def test_a_number_too_large_for_a_float_is_refused_like_any_number_out_of_range(client):
    # 1 followed by 400 zeros: JSON gives an integer that no float can hold.
    for name, value, problem in [
        ("max_points", 5, "must be between 100 and 20000"),
        ("smoothing", 10**400, "must be between 0 and 0.98"),
    ]:
        response = client.put(
            "/api/settings/ui", json={"scope": "global", "values": {"charts": {name: value}}}
        )
        assert response.status_code == 400
        assert response.json() == {
            "detail": [f"dashboard preferences: 'ui.charts.{name}' {problem}; ignored"]
        }
    assert not settings.ui_overrides_path().exists()


@pytest.mark.parametrize("header", ["Origin", "Referer"])
def test_cross_site_updates_are_refused(client, header):
    response = client.put(
        "/api/settings/ui",
        headers={header: "https://untrusted.invalid/page"},
        json={"scope": "global", "values": {"theme": "dark"}},
    )
    assert response.status_code == 403
    assert not settings.ui_overrides_path().exists()
    response = client.put(
        "/api/settings/ui",
        headers={header: "http://localhost:8765"},
        json={"scope": "global", "values": {"theme": "dark"}},
    )
    assert response.status_code == 200


def test_project_appearance_and_disk_failure(client, store, monkeypatch, tmp_path):
    monkeypatch.setenv("TT_PROJECT_DIR", str(tmp_path))
    (tmp_path / "tt.toml").write_text('[ui]\naccent = "#112233"\n', encoding="utf-8")
    settings.register_project("toy", settings.load(), store)

    def unavailable(path):
        raise OSError()

    monkeypatch.setattr(server.shutil, "disk_usage", unavailable)
    payload = client.get("/api/settings?project=toy").json()
    assert payload["project_ui"] == {"accent": "#112233"}
    assert payload["ui"]["accent"] == "#112233"
    assert payload["store_free_bytes"] is None
