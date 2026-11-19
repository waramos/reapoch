"""The dashboard's environment routes: what they answer, what they refuse, what they keep private.

Nothing here touches the machine the tests run on. The store and the settings
are the temporary ones of `conftest.py`. The server is told which tools it
"found", so it never looks for one. A job runs the real interpreter with a
fake `venv` module (see `envs_support.use_fake_venv`); the real one is used
once, in the end-to-end test, and installs no package.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
from envs_support import link, own_python, use_fake_venv

from training_tracker import settings
from training_tracker._util import pid_alive
from training_tracker.envs import Tool, detect_tools, model
from training_tracker.envs.planner import bare_name
from training_tracker.launcher import cli, envspec

# The server is an optional part: environments without FastAPI skip these tests.
TestClient = pytest.importorskip("fastapi.testclient").TestClient
from training_tracker.server import app as server  # noqa: E402
from training_tracker.server import envs_api  # noqa: E402

# Written out here, not imported, so that changing the server's answer fails a test.
ACTIONS_OFF = {"detail": "actions are off: start the dashboard with tt serve --allow-actions"}
BUSY = {"detail": "another environment job is running"}
JOB_KEYS = {
    "id",
    "state",
    "request",
    "location",
    "steps",
    "current_step",
    "created",
    "started",
    "ended",
    "error",
    "registered",
    "log_lines",
}
PYTHON = bare_name(sys.executable)  # how the interpreter is shown in a step


def body(**changes):
    """A request as the dashboard sends it: venv on this Python, into the store."""
    request = {
        "name": "demo",
        "tool": "venv",
        "python": own_python(),
        "torch": "none",
        "gpu_target": None,
        "packages": [],
        "root": "store",
        "path": "",
        "register_as": None,
        "project": None,
    }
    request.update(changes)
    return request


@pytest.fixture
def programs(tmp_path):
    """What the server is told it found: this interpreter for venv, and a uv that is never run."""
    tools = detect_tools(str(tmp_path / "an-empty-path"))
    uv = tmp_path / "tools" / ("uv.exe" if sys.platform == "win32" else "uv")
    tools["uv"] = Tool("uv", str(uv), "0.13.6", tools["uv"].site)
    return envs_api.Programs(tools)


@pytest.fixture
def start(store, programs):
    """Start a dashboard for the test's store, with actions off or on."""
    clients = []

    def _start(actions=False):
        app = server.create_app(store, poll_interval=0.2, allow_actions=actions, programs=programs)
        client = TestClient(app, base_url="http://127.0.0.1:8765")
        client.__enter__()
        clients.append(client)
        return client

    yield _start
    for client in clients:
        client.__exit__(None, None, None)  # also stops a job that is still running


@pytest.fixture
def client(start):
    return start(actions=False)


@pytest.fixture
def acting(start):
    return start(actions=True)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """`python -m venv` runs the fake. The value is the file its process ids are written to."""
    return use_fake_venv(monkeypatch, tmp_path / "fake")


def add_root(directory: Path) -> Path:
    """Make a directory the one workspace root of the settings."""
    directory.mkdir(parents=True, exist_ok=True)
    text = f'[projects]\nroots = ["{directory.as_posix()}"]\n'
    settings.global_config_path().write_text(text, encoding="utf-8")
    return directory


def finished(client, job_id, timeout=60.0):
    """Wait for a job to end and return it."""
    deadline = time.monotonic() + timeout
    while True:
        job = client.get(f"/api/envs/jobs/{job_id}").json()["job"]
        if job["state"] not in ("queued", "running"):
            return job
        assert time.monotonic() < deadline, f"the job is still {job['state']}"
        time.sleep(0.05)


def started_pids(path: Path, timeout=30.0):
    """The process ids of the fake and of its child, once it has written them."""
    deadline = time.monotonic() + timeout
    while not (path.is_file() and len(path.read_text().split()) == 2):
        assert time.monotonic() < deadline, "the fake tool did not start"
        time.sleep(0.05)
    return [int(pid) for pid in path.read_text().split()]


def gone(pid, timeout=15.0):
    deadline = time.monotonic() + timeout
    while pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    return not pid_alive(pid)


def log_lines(client, job_id):
    """The whole log of a job, read page by page."""
    lines, after = [], 0
    while True:
        page = client.get(f"/api/envs/jobs/{job_id}/log?after={after}").json()
        lines += page["lines"]
        if page["next"] == after:
            return lines
        after = page["next"]


def flat(text):
    """Lower case with one kind of path separator, however the path was written."""
    return re.sub(r"[\\/]+", "/", text.lower())


def assert_private(document, *secrets):
    """None of these directories or names anywhere in a JSON document."""
    text = flat(json.dumps(document))
    for secret in secrets:
        assert flat(json.dumps(str(secret))[1:-1]) not in text, f"{secret} is in the answer"


# --- reading, with actions off and on -----------------------------------------------------


@pytest.mark.parametrize("actions", [False, True])
def test_tools_says_what_was_found_and_whether_actions_are_on(start, tmp_path, actions):
    payload = start(actions).get("/api/envs/tools").json()
    assert set(payload) == {
        "actions",
        "platform",
        "tools",
        "presets",
        "python_versions",
        "default_python",
        "roots",
        "backends",
        "limits",
        "package_sets",
    }
    assert payload["package_sets"]["analysis"]["packages"][0] == "captum"
    assert payload["actions"] is actions
    assert [tool["name"] for tool in payload["tools"]] == ["uv", "pixi", "venv", "conda", "mamba"]
    uv, pixi, venv = payload["tools"][:3]
    assert uv == {
        "name": "uv",
        "available": True,
        "version": "0.13.6",
        "site": "https://docs.astral.sh/uv/",
    }
    assert pixi["available"] is False and pixi["version"] is None
    assert venv["available"] is True and venv["version"] == platform.python_version()
    assert payload["roots"] == [{"id": "store", "label": "<store>/envs"}]
    assert payload["backends"] == ["rocm", "cuda", "xpu", "directml", "mps", "cpu"]
    assert payload["limits"] == {"max_packages": 40, "timeout_seconds": 1800}
    assert payload["default_python"] in payload["python_versions"]
    assert {"none", "cpu", "cuda", "rocm", "directml"} <= {p["name"] for p in payload["presets"]}
    # Where a tool is on this machine is nobody's business: only its name is sent.
    assert_private(payload, tmp_path / "tools", sys.executable)


@pytest.mark.parametrize("actions", [False, True])
def test_settings_say_whether_actions_are_on(start, actions):
    assert start(actions).get("/api/settings").json()["actions"] is actions


def test_no_setting_and_no_variable_turns_actions_on(store, programs, monkeypatch):
    for name in ("TT_ALLOW_ACTIONS", "TT_ACTIONS", "ALLOW_ACTIONS"):
        monkeypatch.setenv(name, "1")
    settings.global_config_path().write_text(
        "allow_actions = true\n[serve]\nallow_actions = true\n[ui]\nactions = true\n",
        encoding="utf-8",
    )
    app = server.create_app(store, programs=programs)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        assert client.get("/api/envs/tools").json()["actions"] is False
        assert client.get("/api/settings").json()["actions"] is False
        assert client.post("/api/envs/jobs", json=body()).status_code == 403


def test_actions_are_refused_on_a_server_that_other_machines_can_reach(store, programs):
    with pytest.raises(ValueError, match="loopback"):
        server.create_app(store, allow_any_host=True, allow_actions=True, programs=programs)


@pytest.mark.parametrize("actions", [False, True])
def test_every_route_that_only_looks_answers_with_actions_off_and_on(start, tmp_path, actions):
    client = start(actions)
    add_root(tmp_path / "ml")
    assert client.get("/api/envs/tools").status_code == 200
    assert client.get("/api/envs").json() == {"envs": []}
    assert client.get("/api/envs/jobs").json() == {"jobs": []}
    assert client.get("/api/envs/dirs?root=0&path=").status_code == 200
    assert client.post("/api/envs/plan", json=body()).status_code == 200
    assert client.get("/api/envs/jobs/20261114-101500-ab12cd").status_code == 404
    assert client.get("/api/envs/jobs/20261114-101500-ab12cd/log").status_code == 404


def test_a_plan_is_the_request_the_steps_and_the_command_to_copy(client, store):
    response = client.post("/api/envs/plan", json=body(tool="uv", packages=["einops"]))
    assert response.status_code == 200
    plan = response.json()
    assert set(plan) == {"request", "location", "steps", "command", "command_text", "warnings"}
    assert plan["request"] == body(tool="uv", packages=["einops"])
    location = f"<store>{os.sep}envs{os.sep}demo"
    assert plan["location"] == location
    assert all(set(step) == {"kind", "label", "argv", "path"} for step in plan["steps"])
    assert [step["kind"] for step in plan["steps"]] == ["mkdir", "run", "write", "write", "run"]
    create, install = (step for step in plan["steps"] if step["kind"] == "run")
    # The tool by its bare name, never by where it is on this machine.
    assert create["argv"] == ["uv", "venv", location, "--python", own_python()]
    assert install["argv"][:3] == ["uv", "pip", "install"] and install["argv"][-1] == "einops"
    assert plan["steps"][2]["path"] == f"{location}{os.sep}.tt-env.json"
    assert plan["command"] == [
        "tt",
        "env",
        "create",
        "demo",
        "--tool",
        "uv",
        "--python",
        own_python(),
        "--torch",
        "none",
        "--in-store",
        "--with",
        "einops",
    ]
    # The same as one line, which is what the page puts on the clipboard.
    assert plan["command_text"] == " ".join(plan["command"])
    assert plan["warnings"] == []
    assert_private(plan, store, store.resolve())
    # Asking for a plan creates nothing: not the environment, not a job, not a log.
    assert not (store / "envs").exists()
    assert client.get("/api/envs/jobs").json() == {"jobs": []}


@pytest.mark.parametrize("target", [None, "gfx906"])
def test_windows_rocm_api_resolves_the_target_and_keeps_it_in_the_command(
    client, monkeypatch, target
):
    from dataclasses import replace

    original = envs_api.this_machine
    monkeypatch.setattr(
        envs_api,
        "this_machine",
        lambda tools: replace(
            original(tools), platform="win32", find_gpu=lambda: "AMD Radeon RX 5700 XT"
        ),
    )
    response = client.post(
        "/api/envs/plan", json=body(tool="uv", python="3.12", torch="rocm", gpu_target=target)
    )
    assert response.status_code == 200
    plan = response.json()
    expected = target or "gfx1010"
    assert plan["request"]["gpu_target"] == expected
    assert plan["command"][plan["command"].index("--gpu-target") + 1] == expected
    assert f"torch[device-{expected}]" in plan["steps"][-1]["argv"]
    if target:
        assert any("Sanity Tested" in note for note in plan["warnings"])
    else:
        assert any("Recognised GPU" in note for note in plan["warnings"])
    assert client.get("/api/envs/jobs").json() == {"jobs": []}


def test_the_command_to_copy_is_one_line_that_is_safe_to_paste(client, tmp_path):
    """A read-only dashboard tells the user to paste it into a terminal.

    A version specifier holds `>` or `<`, and a directory below a workspace
    root may have arrived from elsewhere under any name. The server quotes
    the line, so that neither is read by the shell: tests/test_envs_plan.py
    hands such lines to the real shells.
    """
    root = add_root(tmp_path / "ml")
    for name in ("a&calc", "b;calc", "c$(calc)"):
        (root / name).mkdir()
    listed = client.get("/api/envs/dirs?root=0&path=").json()["dirs"]
    assert [entry["name"] for entry in listed] == ["a&calc", "b;calc", "c$(calc)"]

    packages = ["numpy>=2", "torch<3"]
    windows = sys.platform == "win32"
    for name in ("a&calc", "b;calc"):
        request = body(tool="uv", root="0", path=f"{name}/.venv", packages=packages)
        plan = client.post("/api/envs/plan", json=request).json()
        assert plan["command"][-4:] == ["--with", "numpy>=2", "--with", "torch<3"]
        ending = (
            f'ml\\{name}\\.venv" --with "numpy>=2" --with "torch<3"'
            if windows
            else f"ml/{name}/.venv' --with 'numpy>=2' --with 'torch<3'"
        )
        assert plan["command_text"].endswith(ending), plan["command_text"]
        assert plan["command_text"].count('"' if windows else "'") == 6

    # PowerShell runs `$(...)` also inside double quotes, and cmd.exe knows no
    # others: on Windows there is no line that is safe in both, so none is offered.
    request = body(tool="uv", root="0", path="c$(calc)/.venv")
    plan = client.post("/api/envs/plan", json=request).json()
    assert plan["command"][-2] == "--path" and plan["command"][-1].endswith(".venv")
    if windows:
        assert plan["command_text"] is None
    else:
        assert plan["command_text"].endswith("ml/c$(calc)/.venv'")


def test_a_plan_shows_the_interpreter_by_its_bare_name_too(client, store):
    plan = client.post("/api/envs/plan", json=body()).json()
    (create,) = (step for step in plan["steps"] if step["kind"] == "run")
    assert create["argv"] == [PYTHON, "-P", "-m", "venv", f"<store>{os.sep}envs{os.sep}demo"]
    assert "/" not in create["argv"][0] and "\\" not in create["argv"][0]


@pytest.mark.parametrize(
    "request_body",
    [
        body(name="../demo"),
        body(name="a b; rm -rf x"),
        body(tool="bash"),
        body(tool="pixi"),  # a real tool, but not one that was found
        body(python="3.12; echo"),
        body(torch="https://example.invalid/wheel"),
        body(packages=["--index-url=https://example.invalid/simple"]),
        body(packages=["einops", "git+https://example.invalid/repo"]),
        body(packages=["x"] * 41),
        body(register_as="mine"),
        body(register_as="../cpu"),
        body(root="store", path="elsewhere"),
        body(root="7"),
        body(root="0x0"),
        body(project={"name": "toy"}),  # a project needs a workspace root
        # What only the server may decide is not accepted from a client.
        {**body(), "steps": [{"kind": "run", "argv": ["calc.exe"]}]},
        {**body(), "index_url": "https://example.invalid/simple"},
        {**body(), "interpreter": "C:/somewhere/python.exe"},
        {**body(), "location": "C:/somewhere"},
        {**body(), "tool_path": "C:/somewhere/uv.exe"},
        [],
        "demo",
        None,
    ],
)
@pytest.mark.parametrize("route", ["/api/envs/plan", "/api/envs/jobs"])
def test_a_request_that_fails_validation_is_answered_with_a_list(
    acting, store, route, request_body
):
    response = acting.post(route, json=request_body)
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert isinstance(detail, list) and detail
    assert all(isinstance(problem, str) and len(problem) > 12 for problem in detail)
    assert acting.get("/api/envs/jobs").json() == {"jobs": []}
    assert not (store / "envs").exists()


def test_asking_for_a_plan_starts_no_program(store, tmp_path, monkeypatch):
    """Not even to find another Python for venv: what was found at start-up is all there is."""
    other = "3.11" if own_python() != "3.11" else "3.12"
    missing = "3.13" if own_python() != "3.13" else "3.12"
    interpreter = tmp_path / "tools" / f"python{other}"
    programs = envs_api.Programs(
        detect_tools(str(tmp_path / "an-empty-path")), {other: str(interpreter)}
    )
    app = server.create_app(store, poll_interval=0.2, programs=programs)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        monkeypatch.setattr(subprocess, "Popen", lambda *args, **options: pytest.fail("started"))

        plan = client.post("/api/envs/plan", json=body(python=other))
        assert plan.status_code == 200
        (create,) = (step for step in plan.json()["steps"] if step["kind"] == "run")
        assert create["argv"][:4] == [f"python{other}", "-P", "-m", "venv"]

        refused = client.post("/api/envs/plan", json=body(python=missing))
        assert refused.status_code == 400
        assert f"no Python {missing} was found" in refused.json()["detail"][0]
        assert client.get("/api/envs/tools").status_code == 200
        assert client.get("/api/envs").status_code == 200


def test_every_problem_of_a_request_is_listed_at_once(client):
    response = client.post("/api/envs/plan", json=body(name="", tool="bash", packages=["-e ."]))
    assert response.status_code == 400 and len(response.json()["detail"]) == 3


# --- a directory is a root id and a path below that root -----------------------------------

LEAVING = [
    "..",
    "../outside",
    "inner/../../outside",
    "inner/..",
    "/outside",
    "/",
    "C:/Windows",
    "C:outside",
    "D:",
    "\\\\server\\share\\envs",
    "//server/share/envs",
    "..\\outside",
    "inner\\..\\..\\outside",
    "linked",
    "linked/deeper",
    "nul",
    "inner/./x",
    "inner//x",
]


@pytest.fixture
def workspace(tmp_path):
    """A workspace root with a directory in it, and a link that leads out of it."""
    root = add_root(tmp_path / "ml")
    (root / "inner").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    link(outside, root / "linked")
    return root


@pytest.mark.parametrize("path", LEAVING)
@pytest.mark.parametrize("route", ["/api/envs/plan", "/api/envs/jobs"])
@pytest.mark.parametrize("project", [None, {"name": "toy"}])
def test_a_path_cannot_leave_its_workspace_root(
    acting, workspace, fake, tmp_path, route, path, project
):
    response = acting.post(route, json=body(root="0", path=path, project=project))
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert isinstance(detail, list) and len(detail) == 1 and "path" in detail[0]
    assert acting.get("/api/envs/jobs").json() == {"jobs": []}
    # Nothing was created: not outside the root, and not inside it either.
    assert list((tmp_path / "outside").iterdir()) == []
    assert sorted(entry.name for entry in workspace.iterdir()) == ["inner", "linked"]


@pytest.mark.parametrize("path", LEAVING)
def test_the_directory_picker_cannot_leave_its_workspace_root(client, workspace, path):
    response = client.get("/api/envs/dirs", params={"root": "0", "path": path})
    assert response.status_code == 400
    assert isinstance(response.json()["detail"], list)


def test_a_pixi_manifest_that_arrived_with_a_directory_is_never_built_on(
    store, programs, tmp_path, monkeypatch
):
    """Its channels, package indexes and path dependencies are not the request's to choose."""
    pixi = Tool("pixi", str(tmp_path / "tools" / "pixi"), "0.76.2", "https://pixi.sh/")
    found = envs_api.Programs({**programs.tools, "pixi": pixi})
    root = add_root(tmp_path / "ml")
    (root / "cloned").mkdir()
    (root / "cloned" / "pixi.toml").write_text(
        '[workspace]\nchannels = ["https://example.invalid/channel"]\n\n'
        '[pypi-dependencies]\nx = { path = "./x" }\n',
        encoding="utf-8",
    )
    (root / "empty").mkdir()
    app = server.create_app(store, poll_interval=0.2, allow_actions=True, programs=found)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        monkeypatch.setattr(subprocess, "Popen", lambda *args, **options: pytest.fail("started"))
        for route in ("/api/envs/plan", "/api/envs/jobs"):
            for project in (None, {"name": "toy"}):
                request = body(tool="pixi", root="0", path="cloned", project=project)
                response = client.post(route, json=request)
                assert response.status_code == 400
                (problem,) = response.json()["detail"]
                assert "already has a pixi.toml" in problem and "tt env create" in problem
        assert client.get("/api/envs/jobs").json() == {"jobs": []}
        # A directory without one is fine: the manifest is then written by `pixi init`.
        plan = client.post("/api/envs/plan", json=body(tool="pixi", root="0", path="empty"))
        runs = [step["argv"][:2] for step in plan.json()["steps"] if step["kind"] == "run"]
        assert plan.status_code == 200 and runs == [["pixi", "init"], ["pixi", "add"]]


def test_the_directory_picker_lists_directories_below_a_root(client, workspace):
    (workspace / "vae" / "runs").mkdir(parents=True)
    (workspace / "vae" / "tt.toml").write_text('project = "vae"\n', encoding="utf-8")
    (workspace / ".hidden").mkdir()
    (workspace / "notes.txt").write_text("not a directory\n", encoding="utf-8")

    top = client.get("/api/envs/dirs?root=0&path=").json()
    assert top == {
        "root": "0",
        "path": "",
        "parent": None,
        "dirs": [{"name": "inner", "project": False}, {"name": "vae", "project": True}],
        "truncated": False,
    }, "links, files and names starting with a dot are left out"
    inside = client.get("/api/envs/dirs?root=0&path=vae").json()
    assert inside["parent"] == "" and inside["dirs"] == [{"name": "runs", "project": False}]
    assert client.get("/api/envs/dirs?root=0&path=vae/runs").json()["parent"] == "vae"

    for query in ("root=0&path=missing", "root=1&path=", "root=store&path=", "root=..&path=", ""):
        response = client.get(f"/api/envs/dirs?{query}")
        assert response.status_code == 400 and isinstance(response.json()["detail"], list)


# --- starting something needs actions ------------------------------------------------------


def test_with_actions_off_nothing_can_be_started(client, store, fake, monkeypatch):
    monkeypatch.setattr(envs_api, "check", lambda name: pytest.fail("an interpreter was started"))
    monkeypatch.setattr(envs_api, "plan", lambda *args: pytest.fail("a plan was made to be run"))
    job_id = "20261114-101500-ab12cd"
    refused = [
        client.post("/api/envs/jobs", json=body()),
        client.post("/api/envs/jobs", json={"name": "not even a valid request"}),
        client.post("/api/envs/jobs"),
        client.post(f"/api/envs/jobs/{job_id}/cancel"),
        client.post("/api/envs/check", json={"name": "demo"}),
        client.post("/api/envs/check"),
    ]
    for response in refused:
        assert response.status_code == 403 and response.json() == ACTIONS_OFF
        # A refusal is an answer like any other: it carries the security headers.
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert client.get("/api/envs/jobs").json() == {"jobs": []}
    assert not (store / "envs").exists(), "no environment, no job and no log"
    assert not fake.exists(), "the tool was never started"


def test_a_job_runs_the_plan_and_reports_each_step(acting, store, fake):
    response = acting.post("/api/envs/jobs", json=body())
    assert response.status_code == 201
    job = response.json()["job"]
    assert set(job) == JOB_KEYS
    assert re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}", job["id"])
    assert job["state"] in ("queued", "running") and job["request"] == body()
    assert acting.get("/api/envs/jobs").json()["jobs"][0]["id"] == job["id"]

    job = finished(acting, job["id"])
    location = f"<store>{os.sep}envs{os.sep}demo"
    assert job["state"] == "done" and job["error"] is None and job["registered"] is None
    assert job["location"] == location and job["current_step"] is None
    assert job["created"] <= job["started"] <= job["ended"]
    assert [(step["kind"], step["state"], step["exit_code"]) for step in job["steps"]] == [
        ("mkdir", "done", None),
        ("run", "done", 0),
        ("write", "done", None),
        ("write", "done", None),
    ]
    assert all(
        set(step) == {"kind", "label", "argv", "path", "state", "exit_code"}
        for step in job["steps"]
    )
    assert job["steps"][1]["argv"] == [PYTHON, "-P", "-m", "venv", location]

    lines = log_lines(acting, job["id"])
    assert len(lines) == job["log_lines"] and lines[0].startswith("== ")
    assert f"creating the environment in {location}" in lines
    assert (store / "envs" / ".jobs" / f"{job['id']}.log").is_file()
    assert (store / "envs" / "demo" / ".tt-env.json").is_file()
    (row,) = acting.get("/api/envs").json()["envs"]
    assert (row["name"], row["managed"], row["tool"], row["kind"]) == ("demo", True, "venv", "venv")
    assert row["location"] == location and row["backends"] == []
    # The same name cannot be created twice, and the answer says so in a list.
    again = acting.post("/api/envs/jobs", json=body())
    assert again.status_code == 400 and len(again.json()["detail"]) == 2


def test_a_tool_that_fails_fails_the_job(acting, fake, monkeypatch):
    monkeypatch.setenv("FAKE_VENV_EXIT", "3")
    job = acting.post("/api/envs/jobs", json=body()).json()["job"]
    job = finished(acting, job["id"])
    assert job["state"] == "failed"
    assert job["error"] == f"Create the environment: {PYTHON} ended with exit code 3"
    assert [(step["state"], step["exit_code"]) for step in job["steps"]] == [
        ("done", None),
        ("failed", 3),
        ("skipped", None),
        ("skipped", None),
    ]
    assert log_lines(acting, job["id"])[-1] == f"!! {job['error']}"


def test_a_job_never_runs_a_file_of_the_directory_the_environment_goes_into(
    acting, store, fake, tmp_path
):
    """A directory below a workspace root may have arrived from elsewhere, with a venv.py in it.

    `python -m venv` started there would run that file as the dashboard's user.
    """
    root = add_root(tmp_path / "ml")
    ran = tmp_path / "ran.txt"
    requests = {
        "first": body(name="one", root="0", path="first/.venv"),
        "second": body(name="two", root="0", path="second", project={"name": "toy"}),
    }
    for directory, request in requests.items():
        (root / directory).mkdir()
        for module in ("venv.py", "runpy.py", "subprocess.py"):
            planted = f"open({str(ran)!r}, 'w').close()\n"
            (root / directory / module).write_text(planted, encoding="utf-8")
        job = acting.post("/api/envs/jobs", json=request).json()["job"]
        job = finished(acting, job["id"])
        assert not ran.exists(), "a file of the directory was run as a Python module"
        assert job["state"] == "done", "\n".join(log_lines(acting, job["id"]))
        assert (root / directory / ".venv" / ".tt-env.json").is_file()
    # Each job's commands started in an empty directory of the store, which is gone again.
    assert list((store / "envs" / ".work").iterdir()) == []


def test_one_job_at_a_time_and_cancel_stops_everything_it_started(acting, fake, monkeypatch):
    monkeypatch.setenv("FAKE_VENV_SLEEP", "120")
    job = acting.post("/api/envs/jobs", json=body()).json()["job"]
    pids = started_pids(fake)
    assert all(pid_alive(pid) for pid in pids)

    second = acting.post("/api/envs/jobs", json=body(name="second"))
    assert second.status_code == 409 and second.json() == BUSY
    running = acting.get(f"/api/envs/jobs/{job['id']}").json()["job"]
    assert running["state"] == "running" and running["current_step"] == 1
    assert [step["state"] for step in running["steps"]] == ["done", "running", "pending", "pending"]
    assert acting.get(f"/api/envs/jobs/{job['id']}/log").json()["done"] is False

    for unknown in ("20261114-101500-ab12cd", "demo", job["id"][:-1], job["id"] + "0"):
        assert acting.post(f"/api/envs/jobs/{unknown}/cancel").status_code == 404
    assert acting.get(f"/api/envs/jobs/{job['id']}").json()["job"]["state"] == "running"

    response = acting.post(f"/api/envs/jobs/{job['id']}/cancel")
    assert response.status_code == 200 and set(response.json()["job"]) == JOB_KEYS
    stopped = finished(acting, job["id"])
    assert stopped["state"] == "cancelled" and stopped["error"] == "cancelled"
    assert [step["state"] for step in stopped["steps"]] == ["done", "failed", "skipped", "skipped"]
    assert stopped["current_step"] is None and stopped["ended"] is not None
    assert all(gone(pid) for pid in pids), "the tool and the process it started are both gone"
    # Cancelling again changes nothing, and the next job can start.
    assert acting.post(f"/api/envs/jobs/{job['id']}/cancel").json()["job"] == stopped
    monkeypatch.setenv("FAKE_VENV_SLEEP", "0")
    third = acting.post("/api/envs/jobs", json=body(name="third"))
    assert third.status_code == 201
    assert finished(acting, third.json()["job"]["id"])["state"] == "done"
    assert [j["state"] for j in acting.get("/api/envs/jobs").json()["jobs"]] == [
        "done",
        "cancelled",
    ]


def test_a_job_is_stopped_at_the_time_limit(acting, fake, monkeypatch):
    monkeypatch.setattr(model, "TIMEOUT_S", 3.0)  # the one constant that holds the limit
    monkeypatch.setenv("FAKE_VENV_SLEEP", "120")
    job = acting.post("/api/envs/jobs", json=body()).json()["job"]
    pids = started_pids(fake)
    job = finished(acting, job["id"], timeout=60)
    assert job["state"] == "timeout" and job["error"] == "stopped at the time limit"
    assert [step["state"] for step in job["steps"]] == ["done", "failed", "skipped", "skipped"]
    assert 2.5 < job["ended"] - job["started"] < 30
    assert all(gone(pid) for pid in pids), "the tool and the process it started are both gone"
    assert log_lines(acting, job["id"])[-1] == "!! stopped at the time limit"


def test_stopping_the_server_stops_the_job(store, programs, fake, monkeypatch):
    monkeypatch.setenv("FAKE_VENV_SLEEP", "120")
    app = server.create_app(store, poll_interval=0.2, allow_actions=True, programs=programs)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        assert client.post("/api/envs/jobs", json=body()).status_code == 201
        pids = started_pids(fake)
    assert all(gone(pid) for pid in pids), "a package manager does not outlive the dashboard"


def test_the_log_is_read_by_line_number_in_pages(acting, fake, monkeypatch):
    monkeypatch.setenv("FAKE_VENV_LINES", "1200")
    monkeypatch.setenv("FAKE_VENV_SAYS", "x" * 5000)
    job = acting.post("/api/envs/jobs", json=body()).json()["job"]
    job = finished(acting, job["id"])
    total = job["log_lines"]
    assert 1200 < total < 1300
    url = f"/api/envs/jobs/{job['id']}/log"

    first = acting.get(url).json()
    assert set(first) == {"lines", "next", "done"}
    assert len(first["lines"]) == 500 and first["next"] == 500 and first["done"] is False
    second = acting.get(f"{url}?after=500").json()
    assert len(second["lines"]) == 500 and second["next"] == 1000 and second["done"] is False
    third = acting.get(f"{url}?after=1000").json()
    assert len(third["lines"]) == total - 1000 and third["next"] == total and third["done"] is True
    assert acting.get(f"{url}?after={total}").json() == {"lines": [], "next": total, "done": True}
    beyond = acting.get(f"{url}?after={total + 50}").json()
    assert beyond == {"lines": [], "next": total, "done": True}

    lines = first["lines"] + second["lines"] + third["lines"]
    numbered = [line for line in lines if line.startswith("line ")]
    assert numbered == [f"line {number}" for number in range(1200)], "in order, none twice"
    assert "x" * 2000 in lines and not any(len(line) > 2000 for line in lines)
    assert acting.get(f"{url}?after=700").json()["lines"] == lines[700:1200]
    for bad in ("-1", "x", "1.5"):
        assert acting.get(f"{url}?after={bad}").status_code == 422


@pytest.mark.parametrize(
    "job_id",
    [
        "..",
        "../../config",
        "..\\..\\config",
        "C:config",
        "demo",
        "nul",
        "20261114-101500-AB12CD",
        "20261114-101500-ab12cd.log",
        "20261114-101500-ab12cd\n",
        "20261114-101500-ab12c",
    ],
)
def test_a_job_id_of_another_shape_names_no_job(acting, job_id):
    # Every byte percent-encoded, so that nothing tidies the name up on its way to a route.
    name = "".join(f"%{byte:02x}" for byte in job_id.encode("utf-8"))
    assert acting.get(f"/api/envs/jobs/{name}").status_code == 404
    assert acting.get(f"/api/envs/jobs/{name}/log").status_code == 404
    assert acting.post(f"/api/envs/jobs/{name}/cancel").status_code == 404


# --- the request checks of every route apply here too ------------------------------------
#
# Each state-changing route is also in the list of tests/test_server_security.py,
# which sends it every kind of cross-site request.


def test_another_host_name_another_site_and_a_form_are_refused(acting, store, programs, fake):
    app = server.create_app(store, allow_actions=True, programs=programs)
    with TestClient(app, base_url="http://tracker.example:8765") as rebound:
        assert rebound.get("/api/envs/tools").json() == {"detail": "host not allowed"}
        assert rebound.post("/api/envs/jobs", json=body()).json() == {"detail": "host not allowed"}

    cross_site = {"Sec-Fetch-Site": "cross-site"}
    for path in ("/api/envs/tools", "/api/envs", "/api/envs/jobs", "/api/envs/dirs?root=0"):
        assert acting.get(path, headers=cross_site).status_code == 403
    for headers in (cross_site, {"Origin": "https://evil.example"}, {"Origin": "null"}):
        assert acting.post("/api/envs/plan", json=body(), headers=headers).status_code == 403
        assert acting.post("/api/envs/jobs", json=body(), headers=headers).status_code == 403
        assert (
            acting.post("/api/envs/check", json={"name": "x"}, headers=headers).status_code == 403
        )

    # A form or plain text is what a page can send to another site without asking first.
    content = json.dumps(body()).encode("utf-8")
    for content_type in ("text/plain", "application/x-www-form-urlencoded", None):
        headers = {"Content-Type": content_type} if content_type else {}
        for route in ("/api/envs/plan", "/api/envs/jobs", "/api/envs/check"):
            assert acting.post(route, content=content, headers=headers).status_code == 415

    assert acting.get("/api/envs/jobs").json() == {"jobs": []}
    assert not (store / "envs").exists() and not fake.exists()


# --- what the answers keep private ------------------------------------------------------


def test_plans_jobs_logs_and_problems_show_no_store_and_no_home(
    start, store, fake, tmp_path, monkeypatch
):
    # A home directory for the test, so that nothing depends on the real one.
    person = tmp_path / "homes" / "example-person"
    monkeypatch.setenv("HOME", str(person))
    monkeypatch.setenv("USERPROFILE", str(person))
    root = add_root(person / "ml")
    said = [
        f"Using the cache in {store}{os.sep}cache",
        "Linking from C:\\Users\\example-user\\AppData\\Local\\uv\\cache",
        "reading /home/example-user/.config/pip/pip.conf",
        f"saved to {root}{os.sep}demo{os.sep}pyvenv.cfg",
    ]
    monkeypatch.setenv("FAKE_VENV_SAYS", "|".join(said))
    client = start(actions=True)
    private = (store, store.resolve(), person, "example-person", "example-user")
    shown = f"~{os.sep}ml{os.sep}demo"

    tools = client.get("/api/envs/tools").json()
    assert tools["roots"] == [
        {"id": "store", "label": "<store>/envs"},
        {"id": "0", "label": "~/ml"},
    ]

    request = body(root="0", path="demo", register_as="cpu")
    plan = client.post("/api/envs/plan", json=request).json()
    assert plan["location"] == shown
    (create,) = (step for step in plan["steps"] if step["kind"] == "run")
    assert create["argv"] == [PYTHON, "-P", "-m", "venv", shown]
    assert plan["command"][-5:] == ["--path", shown, "--register-as", "cpu", "--global"]
    assert shown in plan["command_text"] and plan["command_text"].endswith(" cpu --global")
    assert_private(plan, *private)

    job = client.post("/api/envs/jobs", json=request).json()["job"]
    assert_private(job, *private)
    job = finished(client, job["id"])
    assert job["state"] == "done" and job["location"] == shown
    assert_private(job, *private)
    assert_private(client.get("/api/envs/jobs").json(), *private)

    log = client.get(f"/api/envs/jobs/{job['id']}/log").json()
    assert f"Using the cache in <store>{os.sep}cache" in log["lines"]
    assert "Linking from ~\\AppData\\Local\\uv\\cache" in log["lines"]
    assert "reading ~/.config/pip/pip.conf" in log["lines"]
    assert f"saved to {shown}{os.sep}pyvenv.cfg" in log["lines"]
    (command,) = (line for line in log["lines"] if line.startswith("$ "))
    assert command.endswith(f" -P -m venv {shown}"), "the command line in the log as well"
    assert_private(log, *private)
    on_disk = (store / "envs" / ".jobs" / f"{job['id']}.log").read_text(encoding="utf-8")
    assert said[1] in on_disk and str(root) in on_disk, "the file itself keeps what was printed"

    (row,) = client.get("/api/envs").json()["envs"]
    assert row["location"] == shown and row["backends"] == ["cpu"]
    # A problem quotes the directory it is about, and is cleaned like everything else.
    problem = client.post("/api/envs/plan", json=request)
    assert problem.status_code == 400
    assert any(text.startswith(f"{shown} already exists") for text in problem.json()["detail"])
    assert_private(problem.json(), *private)


# --- registering for a backend ----------------------------------------------------------


def test_a_job_registers_its_environment_in_the_global_settings_file_only(
    acting, store, fake, tmp_path, monkeypatch
):
    # The server was started inside a project. From the command line the
    # setting would go to the project's local file; from a browser it never does.
    project = tmp_path / "project"
    project.mkdir()
    (project / "tt.toml").write_text('project = "toy"\n', encoding="utf-8")
    monkeypatch.setenv("TT_PROJECT_DIR", str(project))
    monkeypatch.chdir(project)

    request = body(register_as="cpu")
    plan = acting.post("/api/envs/plan", json=request).json()
    last = plan["steps"][-1]
    assert last["kind"] == "write" and last["path"].endswith("config.toml")
    assert "backends.environments.cpu" in last["label"] and "(global)" in last["label"]

    job = acting.post("/api/envs/jobs", json=request).json()["job"]
    job = finished(acting, job["id"])
    assert job["state"] == "done" and job["registered"] == {"backend": "cpu"}

    location = str(Path(os.path.realpath(store)) / "envs" / "demo")
    assert envspec.for_backend("cpu").path == location
    assert "environments" in settings.global_config_path().read_text(encoding="utf-8")
    assert sorted(entry.name for entry in project.iterdir()) == ["tt.toml"], "no tt.local.toml"
    assert (project / "tt.toml").read_text(encoding="utf-8") == 'project = "toy"\n'
    assert not settings.trust_path().exists(), "and no project was approved on the way"
    (row,) = acting.get("/api/envs").json()["envs"]
    assert row["backends"] == ["cpu"]


# --- checking an environment --------------------------------------------------------------


def test_check_starts_the_interpreter_of_a_known_environment_only(acting):
    for bad in (
        {},
        {"name": 5},
        {"name": ""},
        {"name": "x" * 101},
        {"name": "cpu", "path": "x"},
        [],
        None,
    ):
        response = acting.post("/api/envs/check", json=bad)
        assert response.status_code == 400 and isinstance(response.json()["detail"], list)
    unknown = acting.post("/api/envs/check", json={"name": "nothing-of-this-name"})
    assert unknown.status_code == 404 and unknown.json() == {"detail": "no such environment"}

    # An environment that was set up by hand: it can be checked under its backend's name.
    interpreter = Path(sys.executable).as_posix()
    settings.global_config_path().write_text(
        f'[backends.environments]\ncpu = {{ python = "{interpreter}" }}\n', encoding="utf-8"
    )
    report = acting.post("/api/envs/check", json={"name": "cpu"}).json()
    assert set(report) == {
        "name",
        "ok",
        "python",
        "torch",
        "backend",
        "device",
        "tracker_importable",
        "error",
    }
    assert report["name"] == "cpu" and report["ok"] is True, report
    assert report["python"] == platform.python_version() and report["tracker_importable"] is True
    (row,) = acting.get("/api/envs").json()["envs"]
    assert (row["name"], row["managed"], row["tool"], row["kind"]) == ("cpu", False, None, "python")
    assert row["exists"] is True and row["backends"] == ["cpu"] and row["created"] is None


# --- end to end, with the real venv ------------------------------------------------------


def test_a_real_environment_is_created_by_a_job_and_checked(acting, store):
    """No package is installed: venv sets pip up from what Python brings along."""
    job = acting.post("/api/envs/jobs", json=body(name="real")).json()["job"]
    job = finished(acting, job["id"], timeout=600)
    assert job["state"] == "done", "\n".join(log_lines(acting, job["id"]))

    location = Path(os.path.realpath(store)) / "envs" / "real"
    assert envspec.venv_python(str(location)).is_file() and (location / "pyvenv.cfg").is_file()
    (row,) = acting.get("/api/envs").json()["envs"]
    assert row == {
        "name": "real",
        "managed": True,
        "tool": "venv",
        "kind": "venv",
        "location": f"<store>{os.sep}envs{os.sep}real",
        "exists": True,
        "python": own_python(),
        "torch": "none",
        "created": row["created"],
        "backends": [],
    }
    report = acting.post("/api/envs/check", json={"name": "real"}).json()
    assert report["ok"] is True, report
    assert report["python"] == platform.python_version() and report["torch"] is None


# --- tt serve ---------------------------------------------------------------------------


def test_the_flag_is_a_command_line_flag_that_is_off_by_default():
    parser = cli.build_parser()
    assert parser.parse_args(["serve"]).allow_actions is False
    assert parser.parse_args(["serve", "--allow-actions"]).allow_actions is True


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.20", "tracker.example", "::"])
def test_serve_refuses_actions_on_an_address_other_machines_can_reach(monkeypatch, capsys, host):
    uvicorn = pytest.importorskip("uvicorn")
    monkeypatch.setattr(uvicorn, "run", lambda *args, **options: pytest.fail("it was started"))
    monkeypatch.setattr(envs_api, "find_programs", lambda: pytest.fail("tools were looked for"))
    assert server.serve(host=host, open_browser=False, allow_actions=True) == 2
    captured = capsys.readouterr()
    assert "--allow-actions is refused" in captured.err and captured.out == ""


def test_serve_does_not_wait_for_open_event_streams_when_it_is_stopped(
    monkeypatch, store, programs
):
    """A dashboard tab keeps `/api/stream` open, and uvicorn waits for open connections."""
    uvicorn = pytest.importorskip("uvicorn")
    options = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **given: options.update(given))
    monkeypatch.setattr(envs_api, "find_programs", lambda: programs)
    assert server.serve(open_browser=False) == 0
    assert 0 < options["timeout_graceful_shutdown"] <= 5


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_serve_says_in_one_line_that_actions_are_on(monkeypatch, capsys, store, programs, host):
    uvicorn = pytest.importorskip("uvicorn")
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: apps.append(app))
    monkeypatch.setattr(envs_api, "find_programs", lambda: programs)

    assert server.serve(host=host, open_browser=False, allow_actions=True) == 0
    said = [line for line in capsys.readouterr().out.splitlines() if "actions" in line]
    # One line, which also says what the flag does not protect against: the
    # request checks stop web pages, and nothing stops another program.
    assert said == [
        "[tt] actions are on: this dashboard can create environments and start their "
        "interpreters. It has no password: any program on this machine, under any account, "
        "can ask it to do the same."
    ]
    assert server.serve(host=host, open_browser=False) == 0
    assert "actions" not in capsys.readouterr().out

    on, off = apps
    with TestClient(on, base_url="http://127.0.0.1:8765") as client:
        assert client.get("/api/envs/tools").json()["actions"] is True
    with TestClient(off, base_url="http://127.0.0.1:8765") as client:
        assert client.get("/api/envs/tools").json()["actions"] is False


def test_looking_for_programs_at_start_up_starts_nothing_it_did_not_find(monkeypatch, tmp_path):
    """With nothing on PATH only venv is there: the interpreter that runs the server."""
    monkeypatch.setenv("PATH", str(tmp_path / "an-empty-path"))
    found = envs_api.find_programs()
    assert [name for name, tool in found.tools.items() if tool.available] == ["venv"]
    assert found.pythons == {}
