"""What the dashboard server refuses, how it serves untrusted files, and what it keeps private.

The server has no authentication, so these are its whole defence: response
headers, inert artifacts, refusing requests that a page on another site made
the browser send, and leaving machine details out of what it returns.
"""

from __future__ import annotations

import getpass
import json
import os
import re
import shutil
import socket
import stat
import sys
import time
from html.parser import HTMLParser
from pathlib import Path

import pytest
from envs_support import own_python, use_fake_venv

import training_tracker as tt
from training_tracker import settings
from training_tracker.envs import detect_tools, validate_request
from training_tracker.launcher import queue
from training_tracker.launcher.envspec import EnvSpec
from training_tracker.launcher.supervisor import LaunchRequest
from training_tracker.probes.hardware import system_info
from training_tracker.store import RunReader, registry
from training_tracker.store.analysis import list_results, load_result, save_result

fastapi_testclient = pytest.importorskip("fastapi.testclient")
from training_tracker.server import app as server  # noqa: E402
from training_tracker.server import envs_api  # noqa: E402
from training_tracker.server.app import STATIC_DIR, create_app  # noqa: E402

# Written out here, not imported, so that weakening the server fails a test.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
}
PAGE_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; media-src 'self'; connect-src 'self'; object-src 'none'; "
    "base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
)
ARTIFACT_POLICY = "default-src 'none'; sandbox"
ACTIVE_CONTENT = b"<html><body><script>fetch('/api/runs')</script></body></html>"


def _client(**options):
    return fastapi_testclient.TestClient(
        create_app(poll_interval=0.2), base_url="http://127.0.0.1", **options
    )


@pytest.fixture
def run(store):
    active = tt.init(project="proj", name="alpha", config={"lr": 0.1}, argv=[])
    active.log({"train/loss": 1.0}, step=0)
    active.finish()
    return RunReader(active.dir)


@pytest.fixture
def client(run):
    with _client() as test_client:
        yield test_client


@pytest.fixture
def job(store, tmp_path):
    return queue.add(LaunchRequest(command=["python", "train.py"]), cwd=tmp_path)


def _artifact(run, name, content=ACTIVE_CONTENT):
    path = run.paths.artifacts_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return f"/api/runs/{run.id}/artifacts/{name}"


# --- response headers --------------------------------------------------------


@pytest.mark.parametrize("header", sorted(SECURITY_HEADERS))
@pytest.mark.parametrize("target", ["api", "index", "artifact"])
def test_every_kind_of_response_carries_each_security_header(client, run, target, header):
    paths = {"api": "/api/runs", "index": "/", "artifact": _artifact(run, "plot.png")}
    response = client.get(paths[target])
    assert response.status_code == 200
    assert response.headers[header] == SECURITY_HEADERS[header]


def test_pages_and_api_responses_carry_the_dashboard_policy(client, run):
    for path in ("/", "/api/runs", f"/api/runs/{run.id}", "/api/meta"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["Content-Security-Policy"] == PAGE_POLICY
    artifact = client.get(_artifact(run, "plot.png"))
    assert artifact.headers["Content-Security-Policy"] == ARTIFACT_POLICY


def test_refusals_and_errors_carry_the_headers_too(client, run, monkeypatch):
    annotations = f"/api/runs/{run.id}/annotations"
    responses = {
        404: client.get("/api/runs/20200101-000000-nope"),
        405: client.delete("/api/runs"),
        403: client.post(f"/api/runs/{run.id}/stop", headers={"Origin": "https://evil.example"}),
        415: client.post(annotations, content=b"{}", headers={"Content-Type": "text/plain"}),
        422: client.post(annotations),
    }
    with fastapi_testclient.TestClient(create_app(), base_url="http://evil.example") as other:
        responses["another host"] = other.get("/api/runs")
        assert responses["another host"].status_code == 403

    def broken():
        raise RuntimeError("secret detail of the failure")

    monkeypatch.setattr(server, "system_info", broken)
    with _client(raise_server_exceptions=False) as quiet:
        responses[500] = quiet.get("/api/meta")
    assert "secret detail" not in responses[500].text

    for expected, response in responses.items():
        if isinstance(expected, int):
            assert response.status_code == expected
        for header, value in SECURITY_HEADERS.items():
            assert response.headers[header] == value, f"{header} on {expected}"
        assert response.headers["Content-Security-Policy"] == PAGE_POLICY


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.scripts, self.stylesheets, self.problems = [], [], []
        self._in_script = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "script":
            self._in_script = True
            self.scripts.append(attributes.get("src"))
        elif tag == "link" and "stylesheet" in (attributes.get("rel") or ""):
            self.stylesheets.append(attributes.get("href"))
        elif tag in ("base", "iframe", "object", "embed"):
            self.problems.append(f"<{tag}> is not allowed by the policy")
        self.problems += [f"inline handler {name}" for name in attributes if name.startswith("on")]

    def handle_endtag(self, tag):
        if tag == "script":
            self._in_script = False

    def handle_data(self, data):
        if self._in_script and data.strip():
            self.problems.append("inline script")


def test_built_dashboard_loads_under_its_policy(client):
    """`script-src 'self'` and `style-src 'self'` allow only files this server serves."""
    index = STATIC_DIR / "index.html"
    if not index.is_file():
        pytest.skip("the dashboard has not been built")
    page = _Page()
    page.feed(index.read_text(encoding="utf-8"))
    assert page.problems == []
    assert page.scripts and page.stylesheets
    for reference in page.scripts + page.stylesheets:
        assert reference, "a script without src is inline and would be blocked"
        assert "//" not in reference and ":" not in reference, f"{reference} is another origin"
        served = client.get("/" + reference.removeprefix("./").lstrip("/"))
        assert served.status_code == 200, f"{reference} is not served by this server"


def test_interactive_api_pages_are_not_served(client):
    """They load scripts from a public CDN, which the policy forbids."""
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404


# --- artifacts are untrusted --------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["report.html", "figure.svg", "PAGE.HTM", "script.js", "data.json", "notes.txt", "blob"],
)
def test_artifacts_that_a_browser_could_run_are_downloads(client, run, name):
    response = client.get(_artifact(run, name))
    assert response.status_code == 200 and response.content == ACTIVE_CONTENT
    assert response.headers["Content-Type"] == "application/octet-stream"
    assert response.headers["Content-Disposition"].startswith("attachment")
    assert response.headers["Content-Security-Policy"] == ARTIFACT_POLICY
    assert response.headers["X-Content-Type-Options"] == "nosniff"


@pytest.mark.parametrize(
    ("name", "media_type"),
    [
        ("plot.png", "image/png"),
        ("photo.jpg", "image/jpeg"),
        ("photo.JPEG", "image/jpeg"),
        ("anim.gif", "image/gif"),
        ("still.webp", "image/webp"),
        ("clip.wav", "audio/wav"),
        ("clip.flac", "audio/flac"),
        ("clip.mp3", "audio/mpeg"),
        ("clip.ogg", "audio/ogg"),
    ],
)
def test_images_and_audio_are_inline_with_a_type_fixed_by_the_extension(
    client, run, name, media_type
):
    # The content is HTML on purpose: the type must never be guessed from it.
    response = client.get(_artifact(run, name))
    assert response.status_code == 200 and response.content == ACTIVE_CONTENT
    assert response.headers["Content-Type"] == media_type
    assert response.headers["Content-Disposition"].startswith("inline")
    assert response.headers["Content-Security-Policy"] == ARTIFACT_POLICY
    assert response.headers["X-Content-Type-Options"] == "nosniff"


# --- requests from other sites ------------------------------------------------

STATE_CHANGING = (
    "/api/runs/{run_id}/stop",
    "/api/runs/{run_id}/annotations",
    "/api/queue/{job_id}/cancel",
    "/api/settings/ui",
    # The electricity region: a machine setting, written only with --allow-actions.
    "/api/settings/energy",
    # Environments. A plan changes nothing, but making one looks at the disk.
    "/api/envs/plan",
    "/api/envs/jobs",
    "/api/envs/jobs/{env_job_id}/cancel",
    "/api/envs/check",
)
# A request to create an environment, as the dashboard sends it.
ENV_REQUEST = {
    "name": "demo",
    "tool": "venv",
    "python": own_python(),
    "torch": "none",
    "packages": [],
    "root": "store",
    "path": "",
    "register_as": None,
    "project": None,
}
CROSS_SITE = {
    "origin": {"Origin": "https://evil.example"},
    "opaque origin": {"Origin": "null"},
    "referer": {"Referer": "https://evil.example/page.html"},
    "fetch metadata": {"Sec-Fetch-Site": "cross-site"},
    "another port of this host": {"Sec-Fetch-Site": "same-site"},
}
LOCAL = {
    "no origin": {},
    "loopback origin": {"Origin": "http://127.0.0.1:8765"},
    "loopback referer": {"Referer": "http://localhost:8765/"},
    "ipv6 loopback origin": {"Origin": "http://[::1]:8765"},
    "development server": {"Origin": "http://localhost:5173", "Sec-Fetch-Site": "same-origin"},
}


@pytest.fixture
def acting(run, tmp_path, monkeypatch):
    """A dashboard started with `--allow-actions`, which notes what its environment routes did.

    Without the flag the environment routes refuse whoever asks. In the tests
    below a refusal has to come from the request checks, so the flag is on.
    Nothing real is started: `python -m venv` runs a fake that waits to be
    stopped, the server is told which tools it found, and checking an
    environment is only counted.
    """
    use_fake_venv(monkeypatch, tmp_path / "fake")
    monkeypatch.setenv("FAKE_VENV_SLEEP", "120")
    reached = {"plan": 0, "check": 0}

    def validate(*args, **options):
        reached["plan"] += 1
        return validate_request(*args, **options)

    def check(name):
        reached["check"] += 1
        return {"name": name, "ok": True}

    monkeypatch.setattr(envs_api, "validate_request", validate)
    monkeypatch.setattr(envs_api, "check", check)
    programs = envs_api.Programs(detect_tools(str(tmp_path / "an-empty-path")))
    app = create_app(poll_interval=0.2, allow_actions=True, programs=programs)
    with fastapi_testclient.TestClient(app, base_url="http://127.0.0.1") as test_client:
        test_client.reached = reached
        yield test_client  # leaving stops the job that is still running


def _send(client, route, run, job, headers):
    if route in ("/api/envs/plan", "/api/envs/jobs"):
        return client.post(route, json=ENV_REQUEST, headers=headers)
    if route == "/api/envs/check":
        return client.post(route, json={"name": "demo"}, headers=headers)
    if route == "/api/envs/jobs/{env_job_id}/cancel":
        # There has to be a job to cancel. It is started the way the dashboard starts one.
        started = client.post("/api/envs/jobs", json=ENV_REQUEST).json()["job"]
        return client.post(route.format(env_job_id=started["id"]), headers=headers)
    path = route.format(run_id=run.id, job_id=job["id"])
    if route.endswith("/annotations"):
        return client.post(path, json={"add_tags": ["keeper"]}, headers=headers)
    if route.endswith("/settings/ui"):
        body = {"scope": "global", "values": {"theme": "dark"}}
        return client.put(path, json=body, headers=headers)
    if route.endswith("/settings/energy"):
        return client.put(path, json={"region": "DEU"}, headers=headers)
    return client.post(path, headers=headers)


def _changed(client, route, run, job):
    if route == "/api/envs/plan":
        return client.reached["plan"] > 0
    if route == "/api/envs/check":
        return client.reached["check"] > 0
    if route == "/api/envs/jobs":
        return client.get(route).json()["jobs"] != []
    if route == "/api/envs/jobs/{env_job_id}/cancel":
        return client.get("/api/envs/jobs").json()["jobs"][0]["state"] == "cancelled"
    if route.endswith("/stop"):
        return run.paths.stop_file.exists()
    if route.endswith("/annotations"):
        return run.annotations()["tags"] == ["keeper"]
    if route.endswith("/settings/ui"):
        return settings.read_ui_overrides()["global"] == {"theme": "dark"}
    if route.endswith("/settings/energy"):
        settings._forget()
        return settings.load(quiet=True).section("energy").get("region") == "DEU"
    return queue.get(job["id"])["state"] == "cancelled"


def test_the_cross_site_tests_cover_every_state_changing_route(client):
    changing = {
        route.path
        for route in client.app.routes
        if set(getattr(route, "methods", None) or ()) - {"GET", "HEAD", "OPTIONS"}
    }
    assert changing == set(STATE_CHANGING), "add the new route to STATE_CHANGING"


@pytest.mark.parametrize("route", STATE_CHANGING)
@pytest.mark.parametrize("headers", CROSS_SITE.values(), ids=list(CROSS_SITE))
def test_a_page_on_another_site_cannot_change_state(acting, run, job, route, headers):
    response = _send(acting, route, run, job, headers)
    assert response.status_code == 403
    assert response.json()["detail"] in (
        "cross-site request refused",
        "cross-origin request refused",
    )
    assert not _changed(acting, route, run, job)


@pytest.mark.parametrize("route", STATE_CHANGING)
@pytest.mark.parametrize("headers", LOCAL.values(), ids=list(LOCAL))
def test_the_dashboard_and_command_line_clients_can_change_state(acting, run, job, route, headers):
    response = _send(acting, route, run, job, headers)
    assert response.status_code == (201 if route == "/api/envs/jobs" else 200)
    assert _changed(acting, route, run, job)


def test_other_sites_cannot_read_the_api_but_can_link_to_the_dashboard(client, run):
    cross_site = {"Sec-Fetch-Site": "cross-site"}
    assert client.get("/api/runs", headers=cross_site).status_code == 403
    assert client.get(f"/api/runs/{run.id}/verify", headers=cross_site).status_code == 403
    assert client.get(_artifact(run, "plot.png"), headers=cross_site).status_code == 403
    assert client.get("/", headers=cross_site).status_code == 200
    for site in ("same-origin", "none"):
        assert client.get("/api/runs", headers={"Sec-Fetch-Site": site}).status_code == 200


def test_a_server_bound_to_another_address_accepts_only_its_own_origin(run):
    app = create_app(poll_interval=0.2, allow_any_host=True)
    with fastapi_testclient.TestClient(app, base_url="http://tracker.example:8765") as client:
        stop = f"/api/runs/{run.id}/stop"
        for origin in ("https://evil.example", "http://127.0.0.1:8765", "null"):
            assert client.post(stop, headers={"Origin": origin}).status_code == 403
        assert client.post(stop, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
        assert not run.paths.stop_file.exists()
        own = {"Origin": "http://tracker.example:8765"}
        assert client.post(stop, headers=own).status_code == 200
        assert run.paths.stop_file.exists()


@pytest.mark.parametrize(
    "content_type",
    ["text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", None],
)
def test_a_body_that_is_not_json_is_refused(client, run, content_type):
    """Forms and plain text are what a page can send to another site without asking."""
    headers = {"Content-Type": content_type} if content_type else {}
    response = client.post(
        f"/api/runs/{run.id}/annotations", content=b'{"add_tags": ["keeper"]}', headers=headers
    )
    assert response.status_code == 415
    assert run.annotations()["tags"] == []


def test_json_with_a_charset_is_still_json(client, run):
    response = client.post(
        f"/api/runs/{run.id}/annotations",
        content=b'{"add_tags": ["keeper"]}',
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    assert response.status_code == 200 and run.annotations()["tags"] == ["keeper"]


def test_cancelling_needs_the_whole_job_id(client, job):
    """The command line accepts a unique suffix; a guess from a browser must not work."""
    for guess in (job["id"][-1], job["id"][-4:], job["id"][1:]):
        assert client.post(f"/api/queue/{guess}/cancel").status_code == 404
    assert queue.get(job["id"])["state"] == "queued"
    assert client.post(f"/api/queue/{job['id']}/cancel").json()["state"] == "cancelled"


# --- names that become paths ----------------------------------------------------
#
# A run id, a job id, an artifact path and an analysis name each end up as part
# of a path. They arrive in a URL, or in a file that an imported bundle brought.

NO_SUCH_HOST = "tt-no-such-host.invalid"


def _escaped(name):
    """Every byte percent-encoded, so that nothing tidies the name up on its way to a route."""
    return "".join(f"%{byte:02x}" for byte in name.encode("utf-8"))


@pytest.mark.parametrize(
    "run_id",
    [
        "D:name",
        "C:..",
        "D:",
        "20200101-000000-nope:stream",
        "..",
        "..\\runs",
        "20200101-000000-nope\\..",
        "20200101-000000-no\x00pe",
        "\x00",
        "nul",
        "con.txt",
        ".hidden",
        "20200101-000000-NOPE",
        "20200101-000000-nope.",
        "20200101-000000-nope ",
    ],
)
def test_a_run_id_that_is_not_shaped_like_one_is_never_looked_up(client, monkeypatch, run_id):
    """On Windows `D:name` joined to the runs directory is a path on another drive."""
    looked_up = []
    monkeypatch.setattr(server, "is_run_dir", lambda path: looked_up.append(path) or False)
    name = _escaped(run_id)
    assert client.get(f"/api/runs/{name}").status_code == 404
    assert client.post(f"/api/runs/{name}/stop").status_code == 404
    assert client.get(f"/api/runs/{name}/artifacts/plot.png").status_code == 404
    assert client.get(f"/api/runs/{name}/analysis").status_code == 404
    assert client.get(f"/api/compare?runs={name},{name}").status_code == 404
    assert looked_up == []


def test_an_ordinary_run_id_is_looked_up_in_the_runs_directory(client, run, monkeypatch):
    escaped = client.get(f"/api/runs/{_escaped(run.id)}")
    assert escaped.status_code == 200, "escaping alone does not make an id unsafe"
    looked_up = []
    monkeypatch.setattr(server, "is_run_dir", lambda path: looked_up.append(path) or False)
    assert client.get("/api/runs/20200101-000000-nope").status_code == 404
    assert looked_up == [run.paths.root.parent / "20200101-000000-nope"]


@pytest.mark.parametrize(
    "name",
    [
        "../run.json",
        "..\\run.json",
        "sub/../../run.json",
        "/run.json",
        "C:/Windows/win.ini",
        "C:run.json",
        f"\\\\{NO_SUCH_HOST}\\share\\plot.png",
        "plot.png:stream",
        "plot\x00.png",
        "nul",
        "con.png",
        "sub/",
        ".",
    ],
)
def test_an_artifact_path_cannot_leave_the_artifact_directory(client, run, name):
    _artifact(run, "plot.png")
    nested = _artifact(run, "sub/plot.png")
    assert client.get(nested).status_code == 200
    escaped = f"/api/runs/{run.id}/artifacts/{_escaped('sub/plot.png')}"
    assert client.get(escaped).status_code == 200, "escaping alone does not make a path unsafe"
    assert client.get(f"/api/runs/{run.id}/artifacts/{_escaped(name)}").status_code == 404


def test_a_job_id_that_is_not_shaped_like_one_is_never_cancelled(client, store, job):
    """The id names the job's file, and a file in the queue directory can claim any id."""
    hostile = "..\\..\\escaped"
    record = {**job, "id": hostile}
    (store / "queue" / "hostile.json").write_text(json.dumps(record), encoding="utf-8")
    for job_id in (hostile, "D:escaped", "..", "nul", job["id"] + "\x00", job["id"] + ":stream"):
        assert client.post(f"/api/queue/{_escaped(job_id)}/cancel").status_code == 404
    assert {listed["state"] for listed in queue.list_jobs()} == {"queued"}
    assert not list(store.parent.rglob("escaped.json")), "nothing was written outside the queue"
    cancelled = client.post(f"/api/queue/{_escaped(job['id'])}/cancel")
    assert cancelled.json()["state"] == "cancelled"


def test_a_static_file_name_cannot_leave_the_dashboard_directory(client):
    for name in ("..", "D:name", "C:..", "..\\app.py", "nul", "index.html\x00", "index.html:x"):
        assert client.get(f"/{_escaped(name)}").status_code == 404


def test_analysis_names_in_a_manifest_cannot_point_outside_the_run(
    client, run, tmp_path, monkeypatch
):
    """The manifest of an imported run was written by someone else."""
    root = run.paths.root
    directory = root / "analysis"
    save_result(root, "sharpness", "kept", {"loss": 1.0})
    save_result(root, "sharpness", "kept-too", {"loss": 2.0})
    victim = tmp_path / "victim.json"
    victim.write_text(json.dumps({"kind": "private", "name": "victim"}), encoding="utf-8")
    stem = victim.with_suffix("")
    relative = os.path.relpath(stem, directory)
    names = [
        relative,
        relative.replace("\\", "/"),
        str(stem),
        stem.as_posix(),
        "C:victim",
        f"\\\\{NO_SUCH_HOST}\\share\\victim",
        f"//{NO_SUCH_HOST}/share/victim",
        "kept/../kept",
        "nul",
        "",
        ".",
        "..",
        7,
        None,
        ["kept"],
        {"name": "kept"},
    ]
    with open(directory / "manifest.jsonl", "a", encoding="utf-8") as manifest:
        for name in names:
            manifest.write(json.dumps({"name": name, "kind": "sharpness", "created": 9e12}) + "\n")
        manifest.write('[1, 2]\n"text"\n3\nnull\n')
        # A later line for a real result, with a time that is not a number.
        manifest.write(json.dumps({"name": "kept-too", "kind": "sharpness", "created": "x"}) + "\n")

    probed = []
    is_file = Path.is_file
    with monkeypatch.context() as patch:
        patch.setattr(Path, "is_file", lambda self: probed.append(self) or is_file(self))
        assert [entry["name"] for entry in list_results(root)] == ["kept-too", "kept"]
    assert probed and all(path.is_relative_to(root) for path in probed), "nothing else is looked at"

    listed = client.get(f"/api/runs/{run.id}/analysis")
    assert listed.status_code == 200
    assert [entry["name"] for entry in listed.json()] == ["kept-too", "kept"]
    for name in names:
        assert load_result(root, name) is None
        if isinstance(name, str) and name:
            url = f"/api/runs/{run.id}/analysis/{_escaped(name)}"
            assert client.get(url).status_code == 404
    assert load_result(root, "kept")["data"] == {"loss": 1.0}


def test_image_paths_in_an_analysis_record_cannot_point_outside_the_artifacts(
    client, run, tmp_path
):
    root = run.paths.root
    saved = save_result(root, "attribution", "pictures", {}, images={"overlay-0": b"png"})
    assert saved["images"] == ["analysis/pictures/overlay-0.png"]
    victim = tmp_path / "victim.png"
    victim.write_bytes(b"private")
    record = json.loads((root / "analysis" / "pictures.json").read_text(encoding="utf-8"))
    record["images"] += [
        "../run.json",
        os.path.relpath(victim, run.paths.artifacts_dir),
        str(victim),
        victim.as_posix(),
        "C:victim.png",
        f"\\\\{NO_SUCH_HOST}\\share\\victim.png",
        "nul",
        "",
        7,
        None,
    ]
    (root / "analysis" / "pictures.json").write_text(json.dumps(record), encoding="utf-8")
    assert load_result(root, "pictures")["images"] == saved["images"]
    shown = client.get(f"/api/runs/{run.id}/analysis/pictures").json()
    assert shown["images"] == saved["images"]

    # A record that is not an object, or whose list of images is not a list.
    (root / "analysis" / "pictures.json").write_text('["images"]', encoding="utf-8")
    assert load_result(root, "pictures") is None
    assert client.get(f"/api/runs/{run.id}/analysis/pictures").status_code == 404
    record["images"] = str(victim)
    (root / "analysis" / "pictures.json").write_text(json.dumps(record), encoding="utf-8")
    assert load_result(root, "pictures")["images"] == []


@pytest.mark.parametrize("name", ["nul", "con", "COM1", "lpt9.x", "..", "a/b", "a\\b", "C:a", ""])
def test_an_analysis_result_cannot_be_saved_under_an_unsafe_name(run, name):
    with pytest.raises(ValueError, match="invalid analysis name"):
        save_result(run.paths.root, "sharpness", name, {})
    with pytest.raises(ValueError, match="invalid image key"):
        save_result(run.paths.root, "sharpness", "fine", {}, images={name: b"png"})
    assert list_results(run.paths.root) == []


# --- the store on a shared machine ----------------------------------------------


def test_a_stop_request_creates_the_control_directory_for_its_owner_only(client, run, monkeypatch):
    shutil.rmtree(run.paths.control_dir)
    created = []
    # The route writes the request through the stop-file module, which makes the directory.
    from training_tracker.store import control

    private_mkdir = control.private_mkdir
    monkeypatch.setattr(
        control, "private_mkdir", lambda path: created.append(Path(path)) or private_mkdir(path)
    )
    assert client.post(f"/api/runs/{run.id}/stop").status_code == 200
    assert created == [run.paths.control_dir] and run.paths.stop_file.is_file()
    if os.name != "nt":  # permission bits are a POSIX matter
        assert stat.S_IMODE(run.paths.control_dir.stat().st_mode) == 0o700


# --- machine details stay out of responses -----------------------------------

HOST = "tt-host-name.example"
# The lock names this test's own process, so it must say when that process could have begun.
WORKER_STARTED = time.time()
USER = "tt-user-name-example"
TRAINING_PID = 987654320
SUPERVISOR_PID = 987654321
ENVIRONMENT = "D:/venvs/example"
PROJECT = "D:/work/example"
HIDDEN = "not-a-real-value"
COMMAND = [
    f"C:\\Users\\{USER}\\project\\train.py",
    f"--data=/home/{USER}/data",
    "lr=0.1",
    f"api_key={HIDDEN}",
    "--hf-token",
    HIDDEN,
]
SHOWN_COMMAND = [
    "train.py",
    "--data=data",
    "lr=0.1",
    "api_key=<redacted>",
    "--hf-token",
    "<redacted>",
]


def _flat(text):
    """Lower case with one kind of path separator, however the path was written."""
    return re.sub(r"[\\/]+", "/", text.lower())


def _assert_private(document, store):
    """No host, user, process id, local path or credential anywhere in a JSON document."""
    text = _flat(json.dumps(document))
    for secret in (
        HOST,
        USER,
        str(TRAINING_PID),
        str(SUPERVISOR_PID),
        "D:/venvs",
        "D:/work",
        HIDDEN,
    ):
        assert _flat(secret) not in text
    for directory in (store, store.resolve(), Path.home()):
        if len(directory.parts) > 2:  # a home such as `/` would match any path at all
            assert _flat(json.dumps(str(directory))[1:-1]) not in text

    def keys(value):
        if isinstance(value, dict):
            for key, inner in value.items():
                yield key
                yield from keys(inner)
        elif isinstance(value, list):
            for inner in value:
                yield from keys(inner)

    found = set(keys(document))
    assert not found & {"host", "pid", "supervisor_pid", "user", "cwd", "local", "git_root"}


def _rewrite(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def private(store, tmp_path, monkeypatch):
    """A store whose files hold every kind of machine detail, and a client for it.

    The details are written into the run directory here, field by field. What
    the SDK and the launcher record changes over time, and a run made by an
    older version, or imported from someone else, can hold any of them.
    """
    # Whatever the SDK does record on its own is recognisable too.
    monkeypatch.setattr(socket, "gethostname", lambda: HOST)
    monkeypatch.setattr(getpass, "getuser", lambda: USER)
    monkeypatch.setenv("VIRTUAL_ENV", ENVIRONMENT)
    monkeypatch.setattr(sys, "argv", list(COMMAND))
    traceback = f'Traceback (most recent call last):\n  File "{COMMAND[0]}", line 3\n'

    active = tt.init(project="proj", name="alpha", config={"lr": 0.1}, argv=[])
    active.log({"train/loss": 1.0}, step=0)
    active.checkpoints.save({"w": 1}, step=1)
    active.finish()
    run = RunReader(active.dir)
    registry.promote(run, "demo-model")
    other = tt.init(project="proj", name="beta", config={"lr": 0.2}, argv=[])
    other.use_model("demo-model")
    other.finish()

    def status(data):  # the machine and its processes, and a failure that quotes a path
        data.update(host=HOST, pid=TRAINING_PID, supervisor_pid=SUPERVISOR_PID)
        data["failure"] = {"type": "RuntimeError", "message": "boom", "stderr": traceback}

    def provenance(data):  # a run started by `tt run -e venv:...` with a config file
        data["command"] = {"argv": list(COMMAND), "entry": "train.py"}
        data["environment"] = {
            "kind": "venv",
            "name": ENVIRONMENT,
            "python": "3.12.0",
            "fingerprint": "0123456789ab",
            "packages": ["example==1.0", "other==2.0"],
            "launched_as": {
                "kind": "venv",
                "name": ENVIRONMENT,
                "path": ENVIRONMENT,
                "manifest": f"{PROJECT}/pixi.toml",
            },
        }
        data["env_vars"] = {
            "VIRTUAL_ENV": ENVIRONMENT,
            "TT_HOME": str(store),
            "TT_RUN_DIR": str(run.paths.root),
            "PYTORCH_KERNEL_CACHE_PATH": f"{PROJECT}/cache",
            "TT_BACKEND": "cpu",
        }
        data["config_sources"] = {"config_file": f"{PROJECT}/config.toml", "overrides": {}}
        data["local"] = {
            "host": HOST,
            "user": USER,
            "cwd": PROJECT,
            "git_root": PROJECT,
            "interpreter": f"{ENVIRONMENT}/Scripts/python.exe",
            "prefix": ENVIRONMENT,
            "env": {"VIRTUAL_ENV": ENVIRONMENT, "TT_HOME": str(store)},
            "launched_as": {"kind": "venv", "path": ENVIRONMENT},
        }

    _rewrite(run.paths.status_json, status)
    _rewrite(run.paths.provenance_json, provenance)
    run.paths.stderr.write_text(traceback + f"saved to {run.paths.root}\n", encoding="utf-8")
    with open(run.paths.events, "a", encoding="utf-8") as events:
        events.write(json.dumps({"t": 1.0, "type": "relaunch", "command": COMMAND}) + "\n")

    queue.add(
        LaunchRequest(command=["python", *COMMAND], env_spec=EnvSpec("venv", path=ENVIRONMENT)),
        cwd=tmp_path,
        sweep={"id": "sweep-example", "params": {"lr": "0.1", "api_key": HIDDEN}},
    )
    lock = {"pid": os.getpid(), "host": HOST, "started": WORKER_STARTED}
    (store / "queue" / "worker.lock").write_text(json.dumps(lock), encoding="utf-8")

    with _client() as test_client:
        test_client.run, test_client.other, test_client.store = run, RunReader(other.dir), store
        yield test_client


def test_run_detail_has_no_host_user_process_id_or_local_path(private):
    detail = private.get(f"/api/runs/{private.run.id}").json()
    _assert_private(detail, private.store)

    recorded = private.run.status()
    assert (recorded["host"], recorded["pid"]) == (HOST, TRAINING_PID), "the file is kept"
    status = detail["status"]
    # The one point it logged was at step 0.
    assert status["state"] == "finished" and status["last_step"] == 0
    assert not {"host", "pid", "supervisor_pid"} & set(status)
    assert status["failure"]["message"] == "boom"

    assert "local" in private.run.provenance()
    provenance = detail["provenance"]
    assert "local" not in provenance
    environment = provenance["environment"]
    assert environment["launched_as"] == {"kind": "venv", "name": "example"}
    assert environment["name"] == detail["run"]["environment"] == "example"
    assert environment["package_count"] == 2 and "packages" not in environment
    assert provenance["command"]["argv"] == SHOWN_COMMAND
    # A variable that names a local path is left out, not shortened.
    assert provenance["env_vars"] == {"TT_BACKEND": "cpu"}
    assert provenance["config_sources"]["config_file"] == "config.toml"
    assert detail["run"]["failure"]["stderr"].endswith('File "~\\project\\train.py", line 3\n')
    relaunch = [event for event in detail["events"] if event["type"] == "relaunch"]
    assert relaunch[0]["command"] == SHOWN_COMMAND


def test_meta_names_the_store_without_saying_where_it_is(private):
    meta = private.get("/api/meta").json()
    # Pinning the whole shape leaves no room for a host name, user name or process id.
    assert set(meta) == {"version", "store_name", "now", "hardware"}
    assert meta["version"] == tt.__version__ and isinstance(meta["now"], float)
    assert meta["store_name"] == private.store.name
    assert meta["hardware"] == system_info()
    _assert_private(meta, private.store)


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/projects",
        "/api/runs",
        "/api/runs/{run}/logs?stream=stderr",
        "/api/runs/{run}/lineage",
        "/api/runs/{other}/lineage",
        "/api/runs/{run}/verify",
        "/api/runs/{run}/repro",
        "/api/compare?runs={run},{other}",
        "/api/queue",
        "/api/models",
    ],
)
def test_no_other_endpoint_reveals_machine_details(private, endpoint):
    response = private.get(endpoint.format(run=private.run.id, other=private.other.id))
    assert response.status_code == 200
    _assert_private(response.json(), private.store)


def test_what_the_other_endpoints_show_instead(private):
    run_id = private.run.id
    logs = private.get(f"/api/runs/{run_id}/logs?stream=stderr").json()["text"]
    assert 'File "~\\project\\train.py", line 3' in logs
    assert f"saved to <store>{os.sep}runs{os.sep}{run_id}" in logs

    body = private.get("/api/queue").json()
    assert body["worker"] == {"started": WORKER_STARTED}, (
        "the worker's process id and host stay local"
    )
    (listed,) = body["jobs"]
    assert listed["request"]["command"] == ["python", *SHOWN_COMMAND]
    assert listed["request"]["environment"] == {"kind": "venv"}
    assert listed["sweep"]["params"] == {"lr": "0.1", "api_key": "<redacted>"}
    on_disk = queue.get(listed["id"])
    assert on_disk["request"]["command"] == ["python", *COMMAND], "the file is kept"
    assert on_disk["sweep"]["params"]["api_key"] == HIDDEN, "the worker needs the real values"

    inputs = private.get(f"/api/runs/{run_id}/lineage").json()["inputs"]
    assert inputs["environment"]["launched_as"] == {"kind": "venv", "name": "example"}
    assert inputs["environment"]["name"] == "example"
    rerun = private.get(f"/api/runs/{run_id}/repro").json()["command"]
    assert rerun[-len(SHOWN_COMMAND) :] == SHOWN_COMMAND
    comparison = private.get(f"/api/compare?runs={run_id},{private.other.id}").json()
    (names,) = [row for row in comparison["provenance"]["environment"] if row["key"] == "name"]
    assert names["values"][0] == "example" and names["differs"] is True
    (row,) = [r for r in private.get("/api/runs").json()["runs"] if r["id"] == run_id]
    assert row["environment"] == "example"


def test_live_messages_are_cleaned_like_responses(store):
    """The event stream never ends, so its two steps are checked without a client."""
    where = f"{store}{os.sep}runs{os.sep}x{os.sep}train.py"
    row = {"environment": ENVIRONMENT, "failure": {"stderr": f'File "{where}", line 3'}}
    events = [{"t": 1.0, "type": "relaunch", "command": ["python", *COMMAND]}]
    redact = server._Redactor(store)
    for message in (
        {"type": "run", "run": "x", "row": row},
        {"type": "events", "run": "x", "records": events},
        {"type": "error", "error": f"PermissionError(13, 'denied: {where}')"},
    ):
        sent = json.loads(server._dump(server._public_message(message), redact))
        _assert_private(sent, store)
        assert sent["type"] == message["type"]
    assert row["environment"] == ENVIRONMENT, "the indexer's own copy is left alone"


def test_free_text_loses_home_and_store_directories_and_nothing_else(store, tmp_path, monkeypatch):
    home = tmp_path / "Example Person"  # a home outside the usual places, with a space
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    redact = server._Redactor(store)
    project, shown = f"{home}{os.sep}project", f"~{os.sep}project"
    assert (
        redact(f'File "{project}{os.sep}train.py", line 3')
        == f'File "{shown}{os.sep}train.py", line 3'
    )
    assert redact(json.dumps(project)) == json.dumps(shown), "separators escaped as in JSON"
    assert redact(project.replace(os.sep, "/").upper()) == "~/PROJECT"
    assert "Example Person-backup" in redact(f"{home}-backup{os.sep}x"), "a sibling is not the home"
    assert redact(f"{store}{os.sep}runs") == f"<store>{os.sep}runs"
    # Homes of other users, as in a run imported from another machine.
    assert redact(f"C:\\Users\\{USER}\\data") == "~\\data"
    assert redact(f"cd /home/{USER}/data && ls /Users/{USER}") == "cd ~/data && ls ~"
    assert redact(f"/usr/bin:/home/{USER}/bin") == "/usr/bin:~/bin"
    # Not paths to a home directory: left exactly as they are.
    for text in (
        "train/loss",
        "D:/datasets/example",
        "/data/shared/set",
        "https://example.com/users/someone/repo",
        "s3://users/someone/data",
        "http://home/dashboard",
        "analysis/users/plot.png",
        "no separators at all",
    ):
        assert redact(text) == text

    with _client() as client:
        config = {"data": f"{project}{os.sep}data", "cache": "D:/datasets/example"}
        active = tt.init(project="proj", config=config, argv=[])
        active.finish()
        detail = client.get(f"/api/runs/{active.id}")
    assert detail.json()["config"] == {
        "data": f"{shown}{os.sep}data",
        "cache": "D:/datasets/example",
    }


def test_free_text_loses_a_home_directory_however_a_tool_spells_it(store, tmp_path, monkeypatch):
    """The log of an environment job is whatever a package manager printed.

    Git Bash, Cygwin and WSL write `C:\\Users\\NAME` as a path below a mount,
    and an address may hold the separators or the colon percent-encoded.
    """
    home = tmp_path / "Example Person"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    redact = server._Redactor(store)
    for text, shown in (
        (f"/c/Users/{USER}/x", "~/x"),
        (f"/mnt/c/Users/{USER}/x", "~/x"),
        (f"/cygdrive/d/users/{USER}/x", "~/x"),
        (f"cp '/c/Users/{USER}/a.txt' /mnt/c/Users/{USER}", "cp '~/a.txt' ~"),
        (f"C:%5CUsers%5C{USER}", "~"),
        (f"c:%5cusers%5c{USER}%5Cx y", "~ y"),
        (f"C%3A/Users/{USER}/x", "~/x"),
        (f"%2Fhome%2F{USER}", "~"),
    ):
        assert redact(text) == shown, text
    if sys.platform == "win32":
        # This machine's own home and store, on whatever drive they are.
        for directory, shown in ((home, "~"), (store, "<store>")):
            drive, rest = os.path.splitdrive(str(directory))
            below = rest.replace("\\", "/")
            for mount in ("/", "/mnt/", "/cygdrive/"):
                spelled = f"{mount}{drive[0].lower()}{below}/project/x.py"
                assert redact(f"reading {spelled}") == f"reading {shown}/project/x.py"
            encoded = str(directory).replace("\\", "%5C")
            assert redact(f"{encoded}%5Cproject") == f"{shown}%5Cproject"
    # Not a home directory: left exactly as it is.
    for text in (
        "analysis/c/users/plot.png",
        "https://example.com/c/users/someone",
        "/c/data/set",
        "/mnt/data/users",
        "/d/datasets/example",
        "100%5C",
        "a%2Fb",
        "50% of users",
    ):
        assert redact(text) == text


@pytest.mark.parametrize(
    "host,status",
    [
        ("[::1]", 200),
        ("[::1]:8000", 200),
        ("127.0.0.1", 200),
        ("[::2]", 403),
        ("[::1].example", 403),
        ("[::1]:example.invalid", 403),
        ("[::1]:", 403),
        ("::1:2", 403),
        ("localhost:example.invalid", 403),
        ("127.0.0.1:example.invalid", 403),
        ("localhost:8000", 200),
        ("localhost", 200),
        ("localhost.:8765", 200),
        ("localhost..", 403),
        ("user@localhost", 403),
        (":8765", 403),
        ("[]", 403),
        ("127.0.0.1.", 403),
    ],
)
def test_the_ipv6_loopback_address_is_a_loopback_host_with_or_without_a_port(client, host, status):
    assert client.get("/api/runs", headers={"Host": host}).status_code == status


@pytest.mark.parametrize(
    "origin,status",
    [
        ("http://127.0.0.1", 200),
        ("http://localhost:8765", 200),
        ("http://[::1]:8765", 200),
        ("http://localhost:example.invalid", 403),
        ("http://[::1]:example.invalid", 403),
        ("file://localhost/x", 403),
        ("http://example.invalid", 403),
        ("http://localhost.:8765", 200),
        ("http://localhost:8765/page#part", 403),
        ("http://localhost:8765/", 403),
        ("http://user@localhost:8765", 403),
        ("http://localhost:8765?", 403),
        ("http://localhost:8765#", 403),
        ("http://localhost:8765?#", 403),
        ("http://local\thost:8765", 403),
        ("HTTP://LOCALHOST:8765", 200),
        ("http://127.0.0.1:8765\x0c", 403),
        ("\x0bhttp://127.0.0.1:8765", 403),
        ("http://127.0.0.1:8765\x1f", 403),
        (" http://127.0.0.1:8765", 200),
    ],
)
def test_an_origin_is_read_as_strictly_as_a_host(client, run, origin, status):
    response = client.post(
        f"/api/runs/{run.id}/annotations", json={"add_tags": ["keeper"]}, headers={"Origin": origin}
    )
    assert (response.status_code == 403) == (status == 403), response.text
    if status == 200:
        # The same place as a page's address, which may have a path.
        response = client.post(
            f"/api/runs/{run.id}/annotations",
            json={"add_tags": ["keeper"]},
            headers={"Referer": origin + "/runs/x?tab=1"},
        )
        assert response.status_code != 403, response.text


@pytest.mark.parametrize("host", ["LOCALHOST", "Localhost.", "127.0.0.1", "::1"])
def test_a_loopback_name_in_any_case_keeps_the_host_check(monkeypatch, host):
    import uvicorn

    from training_tracker.server import app as server_app

    made = {}

    def create(**options):
        made.update(options)
        return object()

    monkeypatch.setattr(server_app, "create_app", create)
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    server_app.serve(host=host, open_browser=False)
    assert made.get("allow_any_host") is False


@pytest.mark.parametrize(
    "origin,refused",
    [
        ("http://server.example:8765", False),
        ("file://server.example:8765", True),
        ("javascript://server.example:8765", True),
        ("http://other.example:8765", True),
    ],
)
def test_a_server_open_to_other_names_still_wants_a_web_origin(run, origin, refused):
    app = create_app(poll_interval=0.2, allow_any_host=True)
    with fastapi_testclient.TestClient(app, base_url="http://server.example:8765") as client:
        response = client.post(
            f"/api/runs/{run.id}/annotations",
            json={"add_tags": ["keeper"]},
            headers={"Origin": origin},
        )
    assert (response.status_code == 403) == refused, response.text


@pytest.mark.parametrize(
    "host,name",
    [
        ("user@localhost", None),
        ("user@server.example:8765", None),
        (":8765", None),
        ("", None),
        ("[]", None),
        ("[]:8765", None),
        ("localhost:\u0668", None),
        ("server.example:8765", "server.example"),
        ("[::1]:8765", "[::1]"),
    ],
)
def test_a_host_that_is_not_well_formed_has_no_name(host, name):
    from training_tracker.server import app as server_app

    assert server_app._host_name(host) == name
