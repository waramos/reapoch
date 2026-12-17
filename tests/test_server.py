"""The index database and the dashboard API."""

from __future__ import annotations

import json
import math
import os
import time

import pytest

import training_tracker as tt
from training_tracker._util import atomic_write_json
from training_tracker.server.indexer import Indexer, downsample
from training_tracker.store import RunReader
from training_tracker.store.reader import process_started

fastapi_testclient = pytest.importorskip("fastapi.testclient")
from training_tracker.server.app import create_app  # noqa: E402


def test_fallback_page_and_application_title_use_reapoch(store, tmp_path, monkeypatch):
    monkeypatch.setattr("training_tracker.server.app.STATIC_DIR", tmp_path / "unbuilt")
    app = create_app()
    with fastapi_testclient.TestClient(app, base_url="http://127.0.0.1") as client:
        assert app.title == "Reapoch"
        response = client.get("/")
        assert response.status_code == 200
        assert "<title>Reapoch</title>" in response.text
        assert "<h1>Reapoch</h1>" in response.text


def _make_run(name, losses, **kwargs):
    kwargs.setdefault("argv", [])
    run = tt.init(project=kwargs.pop("project", "proj"), name=name, config={"lr": 0.1}, **kwargs)
    for step, loss in enumerate(losses):
        run.log({"train/loss": loss}, step=step)
    run.finish()
    return RunReader(run.dir)


# --- downsampling ----------------------------------------------------------


def test_downsample_keeps_spikes():
    xs = list(range(1000))
    ys = [1.0] * 1000
    ys[437] = 500.0  # one divergence
    ys[811] = -500.0
    out_x, out_y = downsample(xs, ys, 100)
    assert len(out_x) <= 100
    assert 500.0 in out_y and -500.0 in out_y, "min/max bucketing must keep outliers"
    assert out_x == sorted(out_x)


def test_downsample_keeps_gaps_and_short_series():
    assert downsample([1, 2, 3], [1.0, None, 3.0], 100) == ([1, 2, 3], [1.0, None, 3.0])
    xs = list(range(400))
    ys = [float(x) for x in xs]
    ys[200] = None
    _, out_y = downsample(xs, ys, 40)
    assert None in out_y, "a gap must survive so the line still breaks there"


# --- indexer ---------------------------------------------------------------


def test_index_matches_run_directories_and_rebuilds_identically(store):
    first = _make_run("one", [1.0, 0.5, 0.25])
    second = _make_run("two", [2.0, math.nan, 1.0], argv=["lr=0.9"])
    indexer = Indexer()
    indexer.poll(full=True)

    def snapshot():
        rows, total = indexer.rows()
        series = {r["id"]: indexer.series(r["id"]) for r in rows}
        return json.dumps([rows, total, series], sort_keys=True, default=str)

    before = snapshot()
    rows, total = indexer.rows()
    assert total == 2 and [r["name"] for r in rows] == ["two", "one"], "newest first"
    row = indexer.row(first.id)
    assert row["metrics"]["train/loss"] == {
        "count": 3, "min": 0.25, "max": 1.0, "mean": pytest.approx(1.75 / 3),
        "last": 0.25, "last_step": 2,
    }  # fmt: skip
    assert indexer.row(second.id)["params"] == {"lr": 0.9}
    assert indexer.series(second.id)["train/loss"]["value"] == [2.0, None, 1.0]
    assert indexer.row(second.id)["metrics"]["train/loss"]["count"] == 2, "NaN is not counted"

    # The database is a cache: deleting and rebuilding it changes nothing.
    assert indexer.rebuild() == 2
    assert snapshot() == before
    indexer.close()
    indexer.db_path.unlink()
    fresh = Indexer()
    fresh.poll(full=True)
    rows_after, _ = fresh.rows()
    assert json.dumps(rows_after, sort_keys=True, default=str) == json.dumps(
        rows, sort_keys=True, default=str
    )
    fresh.close()


def test_runs_are_listed_by_creation_time_and_only_then_by_id(store, monkeypatch):
    """A run id has a resolution of one second and a random ending, so it cannot order runs."""
    created = {"zzzz": 100.0, "mmmm": 200.0, "aaaa": 200.0, "bbbb": None, "0000": 300.0}
    for suffix, when in created.items():
        monkeypatch.setenv("TT_RUN_DIR", str(store / "runs" / f"20260101-000000-{suffix}"))
        reader = _make_run(suffix, [1.0])
        atomic_write_json(reader.paths.run_json, {**reader.meta(), "created": when})
    monkeypatch.delenv("TT_RUN_DIR")

    indexer = Indexer()
    indexer.poll(full=True)
    rows, total = indexer.rows()
    # Newest first; the id decides between two runs of the same instant; no time sorts last.
    assert total == 5 and [r["name"] for r in rows] == ["0000", "mmmm", "aaaa", "zzzz", "bbbb"]
    assert [r["created"] for r in rows] == [300.0, 200.0, 200.0, 100.0, None]
    page, _ = indexer.rows(limit=2, offset=1)
    assert [r["name"] for r in page] == ["mmmm", "aaaa"], "pages follow the same order"
    assert indexer.rebuild() == 5
    assert [r["name"] for r in indexer.rows()[0]] == [r["name"] for r in rows]
    indexer.close()


def test_indexer_tails_a_live_run_incrementally(store):
    run = tt.init(project="proj", name="live", argv=[])
    indexer = Indexer()
    run.log({"train/loss": 1.0}, step=0)
    run.flush()
    messages = indexer.poll()
    scalars = [m for m in messages if m["type"] == "scalars"]
    assert len(scalars) == 1 and len(scalars[0]["records"]) == 1
    assert indexer.row(run.id)["state"] == "running"

    run.log({"train/loss": 0.5}, step=1)
    run.flush()
    messages = indexer.poll()
    new_points = [r for m in messages if m["type"] == "scalars" for r in m["records"]]
    assert [r["step"] for r in new_points] == [1], "only the new point is read"
    assert indexer.series(run.id)["train/loss"]["step"] == [0, 1]

    assert indexer.poll() == [] or all(m["type"] != "scalars" for m in indexer.poll())
    run.finish()
    indexer.poll()
    assert indexer.row(run.id)["state"] == "finished"
    indexer.close()


def test_indexer_drops_points_superseded_by_a_resume(store, monkeypatch):
    run = tt.init(project="proj", argv=[])
    for step in range(6):
        if step == 3:
            # Three steps are complete: this is when a checkpoint says so.
            run.checkpoints.save({}, step=3)
            time.sleep(0.01)
        run.log({"train/loss": float(step)}, step=step)
    run.finish(status="failed")
    indexer = Indexer()
    indexer.poll(full=True)
    assert indexer.series(run.id)["train/loss"]["step"] == [0, 1, 2, 3, 4, 5]

    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    time.sleep(0.05)
    resumed = tt.init(project="proj", argv=[])
    for step in range(3, 5):
        resumed.log({"train/loss": 100.0 + step}, step=step)
    resumed.finish()
    indexer.poll(full=True)
    series = indexer.series(run.id)["train/loss"]
    assert series["step"] == [0, 1, 2, 3, 4]
    assert series["value"][3:] == [103.0, 104.0]
    indexer.close()


def test_removed_run_directory_leaves_the_index(store):
    import shutil

    reader = _make_run("gone", [1.0])
    indexer = Indexer()
    indexer.poll(full=True)
    shutil.rmtree(reader.paths.root)
    messages = indexer.poll(full=True)
    assert {"type": "removed", "run": reader.id} in messages
    assert indexer.rows() == ([], 0)
    indexer.close()


# --- API -------------------------------------------------------------------


def test_stop_api_replaces_cancels_and_exposes_pending_kind(client):
    run_id = client.first.id
    route = f"/api/runs/{run_id}/stop"
    assert client.post(route, json={"cancel": True}).json() == {
        "ok": True,
        "stop_requested": None,
        "cancelled": False,
    }
    for body, kind in [({}, "step"), ({"kind": "epoch"}, "epoch"), ({"kind": "step"}, "step")]:
        assert client.post(route, json=body).json() == {"ok": True, "stop_requested": kind}
        assert client.get(f"/api/runs/{run_id}").json()["run"]["stop_requested"] == kind
    assert client.post(route, json={"cancel": True}).json() == {
        "ok": True,
        "stop_requested": None,
        "cancelled": True,
    }
    assert client.get(f"/api/runs/{run_id}").json()["run"]["stop_requested"] is None


@pytest.mark.parametrize(
    "body", [{"kind": "batch"}, {"cancel": "yes"}, {"kind": "epoch", "cancel": True}]
)
def test_invalid_stop_bodies_do_not_create_a_request(client, body):
    assert client.post(f"/api/runs/{client.first.id}/stop", json=body).status_code == 400
    assert not client.first.paths.stop_file.exists()


def test_index_notices_stop_file_changes_without_other_run_activity(store):
    from training_tracker.store.control import cancel_stop, request_stop

    reader = _make_run("stop", [1.0])
    indexer = Indexer()
    try:
        indexer.poll()
        for kind in ("epoch", "step"):
            request_stop(reader.paths.stop_file, kind)
            indexer.poll(full=True)
            assert indexer.row(reader.id)["stop_requested"] == kind
        cancel_stop(reader.paths.stop_file)
        indexer.poll(full=True)
        assert indexer.row(reader.id)["stop_requested"] is None
    finally:
        indexer.close()


@pytest.fixture
def client(store):
    first = _make_run("alpha", [1.0, 0.5], project="vision", question="q?")
    second = _make_run("beta", [3.0, math.inf, 2.0], project="audio", argv=["lr=0.9"])
    with fastapi_testclient.TestClient(
        create_app(poll_interval=0.2), base_url="http://127.0.0.1"
    ) as test_client:
        test_client.first, test_client.second = first, second
        yield test_client


def test_run_list_filters_and_reports_keys(client):
    body = client.get("/api/runs").json()
    assert body["total"] == 2
    assert body["metric_keys"] == ["train/loss"] and body["param_keys"] == ["lr"]
    assert [r["name"] for r in client.get("/api/runs?project=vision").json()["runs"]] == ["alpha"]
    assert [r["name"] for r in client.get("/api/runs?q=bet").json()["runs"]] == ["beta"]
    assert client.get("/api/runs?state=running").json()["total"] == 0
    projects = {p["project"]: p["runs"] for p in client.get("/api/projects").json()}
    assert projects == {"vision": 1, "audio": 1}


def test_run_detail_hides_local_details(client):
    detail = client.get(f"/api/runs/{client.first.id}").json()
    assert detail["run"]["question"] == "q?"
    assert "local" not in detail["provenance"]
    assert "packages" not in detail["provenance"]["environment"]
    assert detail["provenance"]["environment"]["package_count"] > 0
    assert detail["metric_keys"] == ["train/loss"]
    raw = json.dumps(detail)
    import getpass

    assert str(client.first.paths.root) not in raw
    assert f'"user": "{getpass.getuser()}"' not in raw


def test_run_detail_says_whether_the_run_holds_its_dirty_patch(client):
    # The artifact manifest never lists the patch, and a dirty run need not have one.
    url = f"/api/runs/{client.first.id}"
    patch = client.first.paths.artifacts_dir / "dirty.patch"
    patch.unlink(missing_ok=True)
    assert client.get(url).json()["patch_saved"] is False
    patch.write_text("diff\n", encoding="utf-8")
    assert client.get(url).json()["patch_saved"] is True


def test_run_detail_reads_telemetry_whose_metrics_are_not_an_object(client):
    """A bundle's telemetry can hold anything where a sample's metrics belong."""
    records = ['{"t": 1.0, "m": 5}', '{"t": 2.0, "m": [1]}', '{"t": 3.0, "m": {"cpu/util": 5.0}}']
    with client.first.paths.system.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(record + "\n" for record in records))
    response = client.get(f"/api/runs/{client.first.id}")
    assert response.status_code == 200
    assert "cpu/util" in response.json()["system_keys"]


def test_metrics_never_contain_nonfinite_json(client):
    response = client.get(f"/api/runs/{client.second.id}/metrics")
    assert "Infinity" not in response.text and "NaN" not in response.text
    assert response.json()["series"]["train/loss"]["value"] == [3.0, None, 2.0]


def test_compare_endpoint(client):
    ids = f"{client.first.id},{client.second.id}"
    body = client.get(f"/api/compare?runs={ids}").json()
    assert body["what_changed"] == ["config"]
    assert client.get(f"/api/compare?runs={client.first.id}").status_code == 400


def test_annotations_and_stop_write_to_the_run_directory(client):
    run_id = client.first.id
    result = client.post(
        f"/api/runs/{run_id}/annotations", json={"add_tags": ["keeper"], "archived": True}
    ).json()
    assert result == {"tags": ["keeper"], "note": "", "archived": True}
    assert client.first.annotations()["archived"] is True, "the file, not the database, is truth"
    assert client.get("/api/runs").json()["total"] == 1, "archived runs are hidden by default"
    assert client.get("/api/runs?archived=true").json()["total"] == 2
    assert client.post(f"/api/runs/{run_id}/annotations", json={}).status_code == 400

    assert client.post(f"/api/runs/{run_id}/stop").json() == {"ok": True, "stop_requested": "step"}
    assert client.first.paths.stop_file.exists()


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        # bool("false") is True: the text once archived the run.
        ({"archived": "false"}, "archived must be a boolean"),
        ({"archived": 0}, "archived must be a boolean"),
        # Each item was written as its Python text: "{'k': 1}", "None" and "3".
        ({"add_tags": [{"k": 1}, None, 3]}, "add_tags must be a list of strings"),
        ({"remove_tags": ["keeper", 3]}, "remove_tags must be a list of strings"),
        ({"tags": ["keeper", None]}, "tags must be a list of strings"),
        ({"tags": "keeper"}, "tags must be a list of strings"),
        ({"note": None}, "note must be a string"),
        ({"note": {"text": "x"}}, "note must be a string"),
        # A request with one unacceptable change writes none of its changes.
        ({"add_tags": ["keeper"], "archived": "true"}, "archived must be a boolean"),
    ],
)
def test_annotations_of_the_wrong_type_are_refused_and_nothing_is_written(client, body, detail):
    response = client.post(f"/api/runs/{client.first.id}/annotations", json=body)
    assert response.status_code == 400
    assert response.json() == {"detail": detail}
    assert not client.first.paths.annotations.exists()
    assert client.first.annotations() == {"tags": [], "note": "", "archived": False}


def test_unknown_run_and_path_tricks_are_404(client):
    assert client.get("/api/runs/20200101-000000-nope").status_code == 404
    assert client.get("/api/runs/..%2F..%2Fsecret").status_code == 404
    escaped = client.get(f"/api/runs/{client.first.id}/artifacts/..%2F..%2Frun.json")
    assert escaped.status_code == 404


def test_artifact_is_served(client, tmp_path):
    artifact = client.first.paths.artifacts_dir / "note.txt"
    artifact.write_text("hello", encoding="utf-8")
    response = client.get(f"/api/runs/{client.first.id}/artifacts/note.txt")
    assert response.status_code == 200 and response.text == "hello"


@pytest.mark.skipif(
    process_started(os.getpid()) is None,
    reason="a process's start time is not read here",
)
def test_a_worker_lock_whose_process_id_passed_to_another_program_shows_no_worker(client):
    from training_tracker.launcher import queue

    lock = queue._lock_path()
    lock.parent.mkdir(parents=True, exist_ok=True)
    stale = {"pid": os.getpid(), "host": "elsewhere", "started": 1_000_000.0}
    lock.write_text(json.dumps(stale), encoding="utf-8")
    assert client.get("/api/queue").json()["worker"] is None
    import socket

    lock.write_text(json.dumps({**stale, "host": socket.gethostname()}), encoding="utf-8")
    assert client.get("/api/queue").json()["worker"] is None


def test_queue_endpoints(client, tmp_path):
    from training_tracker.launcher import queue
    from training_tracker.launcher.supervisor import LaunchRequest

    assert client.get("/api/queue").json() == {"jobs": [], "worker": None}
    job = queue.add(LaunchRequest(command=["python", "train.py"], backend="rocm"), cwd=tmp_path)
    body = client.get("/api/queue").json()
    (listed,) = body["jobs"]
    assert listed["id"] == job["id"] and listed["state"] == "queued"
    assert "cwd" not in listed, "the working directory is a local path"
    assert str(tmp_path) not in json.dumps(body)

    cancelled = client.post(f"/api/queue/{job['id']}/cancel").json()
    assert cancelled["state"] == "cancelled"
    assert client.post(f"/api/queue/{job['id']}/cancel").status_code == 409
    assert client.post("/api/queue/nope/cancel").status_code == 404


def test_models_endpoint_lists_versions_without_local_paths(client):
    from training_tracker.store import registry

    assert client.get("/api/models").json() == []
    run = tt.init(project="proj", name="src", argv=[])
    run.checkpoints.save({"w": 1}, step=5, metrics={"val/loss": 0.5})
    run.finish()
    registry.promote(RunReader(run.dir), "demo-model", note="first")
    (model,) = client.get("/api/models").json()
    (version,) = model["versions"]
    assert model["name"] == "demo-model" and version["version"] == 1
    assert version["step"] == 5 and version["note"] == "first" and "path" not in version


def test_analysis_and_lineage_endpoints(client):
    from training_tracker.store import registry
    from training_tracker.store.analysis import save_result

    run_id = client.first.id
    assert client.get(f"/api/runs/{run_id}/analysis").json() == []
    save_result(client.first.paths.root, "sharpness", "sharpness-step2", {"loss": float("inf")})
    (summary,) = client.get(f"/api/runs/{run_id}/analysis").json()
    assert summary["kind"] == "sharpness" and summary["name"] == "sharpness-step2"
    record = client.get(f"/api/runs/{run_id}/analysis/sharpness-step2").json()
    assert record["data"] == {"loss": None}
    assert client.get(f"/api/runs/{run_id}/analysis/nope").status_code == 404
    assert client.get(f"/api/runs/{run_id}/analysis/..%2Frun").status_code == 404

    parent = tt.init(project="proj", name="parent", argv=[])
    parent.checkpoints.save({"w": 1}, step=1)
    parent.finish()
    registry.promote(RunReader(parent.dir), "base")
    child = tt.init(project="proj", name="child", argv=[])
    child.use_model("base")
    child.finish()

    graph = client.get(f"/api/runs/{child.id}/lineage").json()
    assert graph["parents"][0]["name"] == "base" and graph["parents"][0]["run_id"] == parent.id
    assert graph["ancestry"]["parents"][0]["from_run"]["id"] == parent.id
    upstream = client.get(f"/api/runs/{parent.id}/lineage").json()
    assert [c["id"] for c in upstream["children"]] == [child.id]
    assert upstream["outputs"]["models"][0]["name"] == "base"

    assert client.get(f"/api/runs/{parent.id}/verify").json()["ok"] is True
    checks = client.get(f"/api/runs/{child.id}/repro").json()["checks"]
    assert "model base v1" in [c["name"] for c in checks]


def test_requests_for_another_host_are_refused(store):
    with fastapi_testclient.TestClient(create_app(), base_url="http://evil.example") as other:
        assert other.get("/api/runs").status_code == 403


def test_logs_endpoint(client):
    client.first.paths.stdout.write_bytes(b"line one\nline two\n")
    body = client.get(f"/api/runs/{client.first.id}/logs?stream=stdout&tail=9").json()
    assert body["text"] == "line two\n" and body["size"] == 18
    assert client.get(f"/api/runs/{client.first.id}/logs?stream=nope").status_code == 400


def test_keys_failure_messages_and_model_environments_carry_no_directory(client, monkeypatch):
    from training_tracker.server import app as server_app
    from training_tracker.store import registry

    cleaned = server_app._clean({"a/b": [{"k": "v"}], 3: "x"}, str.upper)
    assert cleaned == {"A/B": [{"K": "V"}], 3: "X"}
    # Two names that redact to one are both still there.
    alike = server_app._clean({"a/loss": 1, "A/LOSS": 2, "a/Loss": 3}, str.upper)
    assert alike == {"A/LOSS": 1, "A/LOSS (2)": 2, "A/LOSS (3)": 3}
    # A number is not given that is the name of another entry: that entry keeps its name.
    real = server_app._clean({"a": 1, "A": 2, "A (2)": 3}, str.upper)
    assert real == {"A": 1, "A (3)": 2, "A (2)": 3}

    row = {"environment": "D:/venvs/example", "failure": {"message": "no D:/data/set/train.csv"}}
    shown = server_app._public_row(row)
    assert shown == {"environment": "example", "failure": {"message": "no train.csv"}}
    assert server_app._public_row({"failure": None}) == {"failure": None}
    events = server_app._public_events(
        [
            {"type": "run_end", "failure": {"type": "E", "message": "no D:/data/set/train.csv"}},
            {"type": "environment_changed", "previous": "D:/venvs/old", "current": "D:/venvs/new"},
            {"type": "note", "previous": "D:/kept/as/it/is"},
            "text",
            {"type": "best_checkpoint", "path": "D:/work/out/checkpoint-100"},
            {"type": "exception", "message": "no D:/a/b.csv", "traceback": "at D:/a/c.py"},
            {"type": "run_end", "failure": {"message": "x", "traceback": "at D:/a/c.py"}},
        ]
    )
    assert events[4:] == [
        {"type": "best_checkpoint", "path": "checkpoint-100"},
        {"type": "exception", "message": "no b.csv", "traceback": "at c.py"},
        {"type": "run_end", "failure": {"message": "x", "traceback": "at c.py"}},
    ]
    del events[4:]
    assert events == [
        {"type": "run_end", "failure": {"type": "E", "message": "no train.csv"}},
        {"type": "environment_changed", "previous": "old", "current": "new"},
        {"type": "note", "previous": "D:/kept/as/it/is"},
        "text",
    ]

    run = tt.init(project="proj", name="src", argv=[])
    run.checkpoints.save({"w": 1}, step=5, metrics={"val/loss": 0.5})
    run.finish()
    registry.promote(RunReader(run.dir), "demo-model")
    real = registry.get_model

    def elsewhere(*args):
        model = real(*args)
        model["lineage"]["environment"] = {"kind": "venv", "name": "D:/venvs/example"}
        return model

    monkeypatch.setattr(registry, "get_model", elsewhere)
    (model,) = client.get("/api/models").json()
    assert model["versions"][0]["lineage"]["environment"] == {"kind": "venv", "name": "example"}
