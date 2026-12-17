"""Imported runs must be safe to render both on first load and after a live update."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from crafted_support import CRAFTED, GOOD, HUGE, lines, two_runs

from training_tracker._util import atomic_write_json
from training_tracker.paths import queue_dir, runs_dir
from training_tracker.store import RunReader, registry

pytest.importorskip("fastapi")
from training_tracker.server import app as server  # noqa: E402

OBJECT = {"x": 1}
SAMPLE = {
    "step": 1,
    "t": 2,
    "total": 3,
    "data": 1,
    "other": 1,
    "phases": {"compute": 1},
    "synced": False,
}
BACKEND = {"backend": OBJECT, "device_name": OBJECT, "framework": OBJECT, "fallback_from": OBJECT}
EVENTS = lines({"type": OBJECT, "t": 1}, {"type": "bad", "t": HUGE}, {"type": "note", "t": 2})
POINT = {"step": 1, "t": 2, "m": {"loss": 0.5}}
SERIES = {
    "metrics/scalars.jsonl": lines({**POINT, "step": True}, {**POINT, "t": "2"}, POINT),
    "metrics/system.jsonl": lines({"t": True, "m": {"power": 7}}, {"t": 2, "m": {"power": 3}}),
}
JOB = {
    "id": CRAFTED,
    "state": "queued",
    "created": HUGE,
    "request": {"backend": OBJECT, "command": "bad"},
    "sweep": {"id": "study", "params": [1]},
}
CHECKPOINT = {"file": "a.pt", "step": 1, "size": 1, "metrics": {"loss": 2, "bad": True}}
MANIFEST = {
    "name": "example",
    "kind": "sharpness",
    "created": HUGE,
    "step": OBJECT,
    "title": OBJECT,
}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))


@pytest.fixture
def dashboard(store, tmp_path):
    app = server.create_app(poll_interval=3600.0)
    routes = {route.name: route.endpoint for route in app.routes if hasattr(route, "endpoint")}

    def load(files):
        two_runs(store, tmp_path, files)
        messages = app.state.indexer.poll(full=True)
        assert not [m for m in messages if m["type"] == "error"]
        return routes, {
            m["type"]: server._public_message(m) for m in messages if m["run"] == CRAFTED
        }

    try:
        yield load
    finally:
        app.state.indexer.close()


@pytest.mark.parametrize("bad", [7, HUGE, [1], OBJECT, True])
def test_run_rows(dashboard, bad):
    fields = ("project", "name", "group", "question", "prediction", "baseline")
    meta = {
        **dict.fromkeys(fields, bad),
        "tags": ["keep", bad],
        "created": HUGE,
    }
    routes, live = dashboard({"run.json": meta})
    listing = routes["runs"](limit=200, offset=0)
    assert {r["id"] for r in listing["runs"]} == {GOOD, CRAFTED}
    listed = next(r for r in listing["runs"] if r["id"] == CRAFTED)
    for row in (listed, routes["run_detail"](CRAFTED)["run"], live["run"]["row"]):
        assert all(row[key] is None for key in fields)
        assert row["created"] is None
        assert row["tags"] == ["keep", "imported"]


def test_previously_indexed_row_and_live_copy():
    row = {
        "name": OBJECT,
        "backend": OBJECT,
        "backend_status": "reported",
        "tags": [OBJECT, "tag"],
        "note": 7,
        "archived": "false",
        "flags": [OBJECT],
        "result": {"metric": OBJECT, "step": 1, "value": 2, "kind": "best"},
        "metrics": {"bad": None, "loss": {"count": 1, "last": True, "mean": HUGE}},
        "params": "bad",
    }
    shown = server._public_row(row)
    assert shown == server._public_message({"type": "run", "run": CRAFTED, "row": row})["row"]
    assert shown == {
        "name": None,
        "backend": None,
        "backend_status": "unverified",
        "tags": ["tag"],
        "note": "",
        "archived": False,
        "flags": [],
        "result": None,
        "metrics": {"loss": {"count": 1, "last": None}},
        "params": {},
    }
    assert row["tags"] == [OBJECT, "tag"]


def test_project_choices_and_annotations(dashboard):
    routes, _ = dashboard({"run.json": {"project": OBJECT, "tags": ["keep", OBJECT]}})
    assert {r["project"] for r in routes["projects"]()} == {"survey", None}
    assert routes["annotate"](CRAFTED, {"note": "test"})["tags"] == ["keep", "imported"]


def test_failure_peaks_and_optional_row_fields(dashboard):
    status = {
        "state": "failed",
        "last_step": HUGE,
        "exit_code": True,
        "failure": {"type": OBJECT, "message": "error", "stderr": [1]},
        "peaks": {"ok": 2, "bad": HUGE, "also_bad": False},
    }
    routes, live = dashboard(
        {
            "status.json": status,
            "run.json": {"instrumented": OBJECT},
            "provenance.json": {
                "environment": {"name": OBJECT},
                "hardware": {"gpu": OBJECT},
                "code": {"dirty": 1},
            },
        }
    )
    detail = routes["run_detail"](CRAFTED)
    for row in (detail["run"], detail["status"], live["run"]["row"]):
        assert row["failure"] == {"message": "error"}
        assert row["peaks"] == {"ok": 2}
        assert row["exit_code"] is row["last_step"] is None
    assert detail["run"]["instrumented"] is False
    assert detail["run"]["dirty"] is detail["run"]["environment"] is detail["run"]["gpu"] is None


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        (field, bad)
        for field, values in {
            "command": ["text", 7, OBJECT, True],
            "seed": ["text", 7, [1], OBJECT, True],
            "generators": ["text", None, float("inf")],
            "datasets": [None, float("inf")],
            "backend_history": [7, "text", OBJECT, True],
            "config_sources": ["text", 7, HUGE, True],
        }.items()
        for bad in values
    ],
)
def test_provenance_fields(dashboard, field, bad):
    source, expected = {
        "command": ({"command": {"argv": bad}}, {"command": {"argv": []}}),
        "seed": ({"seed": bad}, {"seed": None}),
        "generators": (
            {"seed": {"value": 0, "generators": bad}},
            {"seed": {"value": 0, "generators": []}},
        ),
        "datasets": ({"datasets": {"digits": bad}}, {"datasets": {}}),
        "backend_history": ({"backend_history": bad}, {"backend_history": []}),
        "config_sources": (
            {"config_sources": {"overrides": bad}},
            {"config_sources": {"overrides": {}}},
        ),
    }[field]
    routes, _ = dashboard({"provenance.json": source})
    assert routes["run_detail"](CRAFTED)["provenance"] == expected
    assert server._public_provenance(source) == expected


def test_nested_provenance_preserves_redaction_and_valid_neighbours():
    source = {
        "command": {"argv": ["train.py", OBJECT, "--token", "private"], "entry": 4},
        "seed": {"value": 1, "generators": [7, "random"]},
        "backend": {"backend": OBJECT, "capabilities": {"errors": {"fp32": OBJECT}}},
        "backend_history": [None, {"backend": "cpu", "framework": []}],
        "backend_sessions": [{"backend": {"backend": "cpu"}}, 7],
        "config_sources": [],
        "hardware": 7,
        "environment": True,
        "local": {"pid": 1},
    }
    shown = server._public_provenance(source)
    assert shown["command"] == {"argv": ["train.py", "--token", "<redacted>"], "entry": None}
    assert shown["seed"] == {"value": 1, "generators": ["random"]}
    assert shown["backend"] == {"backend": None, "capabilities": {"errors": {}}}
    assert shown["backend_history"] == [{"backend": "cpu", "framework": None}]
    assert shown["backend_sessions"][-1] == {}
    assert shown["config_sources"] == shown["hardware"] == {}
    assert shown["environment"] == {"package_count": 0} and "local" not in shown
    assert source["backend"]["backend"] == OBJECT


@pytest.mark.parametrize("bad", [7, HUGE, OBJECT, True])
def test_lineage_and_provenance(dashboard, bad):
    provenance = {
        "code": {"commit": bad, "dirty": OBJECT},
        "datasets": {"digits": {"sha256": bad, "files": True, "bytes": HUGE, "alias": OBJECT}},
    }
    declared = lines(
        {"type": "checkpoint", "file": "a.pt", "sha256": bad},
        {"type": "run", "run_id": GOOD, "role": OBJECT},
        {"type": OBJECT},
    )
    routes, _ = dashboard(
        {"provenance.json": provenance, "lineage.jsonl": declared, "run.json": {"name": OBJECT}}
    )
    graph = routes["run_lineage"](CRAFTED)
    assert graph["inputs"]["code"] == {"commit": None}
    assert graph["inputs"]["datasets"] == [{"alias": "digits"}]
    assert graph["inputs"]["declared"] == [
        {"type": "checkpoint", "file": "a.pt"},
        {"type": "run", "run_id": GOOD},
    ]
    assert "via" not in graph["ancestry"]["parents"][0]
    for node in (graph["run"], graph["ancestry"], routes["run_lineage"](GOOD)["children"][0]):
        assert node["name"] is node["commit"] is node["dirty"] is None
    detail = routes["run_detail"](CRAFTED)["provenance"]
    assert detail["datasets"] == {"digits": {}} and detail["code"] == {"commit": None}


def test_backend_sessions_in_rows_comparison_and_segments(dashboard):
    provenance = {"backend_sessions": [{"session": 1, "backend": BACKEND, "requested": OBJECT}]}
    routes, live = dashboard(
        {"provenance.json": provenance, "metrics/timing.jsonl": lines({**SAMPLE, "session": 1})}
    )
    detail = routes["run_detail"](CRAFTED)
    compared = routes["compare_runs"](f"{CRAFTED},{GOOD}")
    listed = next(r for r in routes["runs"](limit=200, offset=0)["runs"] if r["id"] == CRAFTED)
    for row in (listed, live["run"]["row"], detail["run"], compared["runs"][0]):
        assert all(row[k] is None for k in (*BACKEND, "backend_requested"))
    assert all(row["values"] == [None, None] for row in compared["provenance"]["backend"])
    assert detail["provenance"]["backend_sessions"][0]["backend"] == dict.fromkeys(BACKEND)
    assert detail["timing"] == compared["timing"][0] == routes["run_timing"](CRAFTED)["breakdown"]
    segment = detail["timing"]["segments"][0]
    assert segment["backend"] is segment["framework"] is segment["device_name"] is None


def test_manifest_entries(dashboard):
    artifact = {"file": "a.txt", "kind": "file", "size": 2, "step": None, "sha256": "ok"}
    routes, _ = dashboard(
        {
            "artifacts/manifest.jsonl": lines(
                {**artifact, "kind": OBJECT},
                {**artifact, "size": True},
                {**artifact, "step": OBJECT},
            ),
            "checkpoints/manifest.jsonl": lines(CHECKPOINT, {"file": "missing.pt", "step": 2}),
            "checkpoints/a.pt": "x",
        }
    )
    detail = routes["run_detail"](CRAFTED)
    assert detail["artifacts"] == [artifact]
    assert detail["checkpoints"] == [{**CHECKPOINT, "metrics": {"loss": 2}}]
    outputs = routes["run_lineage"](CRAFTED)["outputs"]
    assert outputs["artifacts"] == [artifact] and outputs["checkpoints"] == []


def test_events_in_detail_and_live_messages(dashboard):
    routes, live = dashboard({"events.jsonl": EVENTS})
    events = routes["run_detail"](CRAFTED)["events"]
    assert events == live["events"]["records"]
    assert [e["type"] for e in events] == ["note", "imported"]


@pytest.mark.parametrize(
    "bad",
    [
        OBJECT,
        *[
            {**SAMPLE, key: value}
            for key, value in (
                ("t", HUGE),
                ("step", True),
                ("total", float("inf")),
                ("data", []),
                ("other", "1"),
                ("synced", 1),
            )
        ],
    ],
)
def test_timing_records_and_means(dashboard, bad):
    routes, _ = dashboard({"metrics/timing.jsonl": lines(bad, SAMPLE)})
    timing = routes["run_timing"](CRAFTED)
    assert timing["records"] == [SAMPLE]
    assert timing["breakdown"]["profiled_steps"] == 1
    assert timing["breakdown"] == routes["run_detail"](CRAFTED)["timing"]


def test_timing_phases_and_optional_fields(dashboard):
    bad = {
        **SAMPLE,
        "session": HUGE,
        "warmup": OBJECT,
        "mean_total": True,
        "n": 1.5,
        "phases": {"compute": 1, "bad": False, "huge": HUGE},
        "inclusive": None,
    }
    routes, _ = dashboard({"metrics/timing.jsonl": lines(bad, {**SAMPLE, "phases": None})})
    assert routes["run_timing"](CRAFTED)["records"] == [
        {**SAMPLE, "inclusive": {}},
        {**SAMPLE, "phases": {}},
    ]


def test_repro_command_and_seed(dashboard):
    routes, _ = dashboard(
        {
            "provenance.json": {"seed": {"value": OBJECT}, "backend": {"backend": OBJECT}},
            "launch.json": {"command": ["train.py", OBJECT], "backend": OBJECT},
        }
    )
    repro = routes["run_repro"](CRAFTED)
    assert repro["command"] == ["tt", "run", "--", "train.py"]
    assert repro["seed"] is None


def test_model_from_an_imported_checkpoint(dashboard, store):
    routes, _ = dashboard(
        {
            "run.json": {"name": OBJECT},
            "provenance.json": {"code": {"commit": 7}, "backend": BACKEND},
            "checkpoints/manifest.jsonl": lines(CHECKPOINT),
            "checkpoints/a.pt": "x",
        }
    )
    registry.promote(RunReader(runs_dir(store) / CRAFTED), "sample")
    version = routes["models"]()[0]["versions"][0]
    assert version["run_name"] is None and version["metrics"] == {"loss": 2}
    assert all(version["lineage"][k] is None for k in ("commit", "framework", "backend"))


@pytest.mark.parametrize(
    ("kind", "data", "expected"),
    [
        ("sharpness", {"notes": [OBJECT, "ok"]}, {"notes": ["ok"]}),
        (
            "landscape_1d",
            {"x": 7, "loss": True, "markers": [None]},
            {"x": [], "loss": [], "markers": []},
        ),
        (
            "landscape_2d",
            {"x": [1], "y": [2], "loss": [None], "trajectory": [None]},
            {"x": [], "y": [], "loss": [], "trajectory": []},
        ),
        (
            "cka",
            {"rows": ["a"], "cols": ["a"], "matrix": [[OBJECT]]},
            {"rows": [], "cols": [], "matrix": []},
        ),
        (
            "embedding_2d",
            {"points": [None], "labels": 7, "label_names": [OBJECT]},
            {"points": [], "labels": [], "label_names": []},
        ),
        ("probe", {"probes": [{"layer": OBJECT}]}, {"probes": []}),
        (
            "representation",
            {"layers": [None], "spectrum": {"a": 2}},
            {"layers": [], "spectrum": {"a": []}},
        ),
        ("attribution", {"items": [None]}, {"items": []}),
        (
            "token_attribution",
            {"items": [{"index": 0, "scores": 7, "tokens": ["a"]}]},
            {"items": []},
        ),
        ("latent", {"kl_per_dim": OBJECT}, {"kl_per_dim": []}),
    ],
)
def test_analysis_arrays_and_summaries(dashboard, kind, data, expected):
    record = {**MANIFEST, "kind": kind, "params": True, "data": data}
    routes, _ = dashboard(
        {"analysis/manifest.jsonl": lines(MANIFEST), "analysis/example.json": record}
    )
    shown = routes["run_analysis"](CRAFTED, "example")
    assert shown["data"] == expected
    assert shown["params"] == {} and shown["images"] == [] and shown["step"] is None
    summary = routes["run_analyses"](CRAFTED)
    assert summary == routes["run_lineage"](CRAFTED)["outputs"]["analyses"]
    assert summary == [{**MANIFEST, "title": "", "step": None, "created": 0}]


def test_stream_endpoint(dashboard, store):
    routes, _ = dashboard({"run.json": {"name": OBJECT}})

    async def read_update():
        response = await routes["stream"](None)
        messages = response.body_iterator
        try:
            assert await anext(messages) == ": connected\n\n"
            with (runs_dir(store) / CRAFTED / "events.jsonl").open(
                "a", encoding="utf-8", newline="\n"
            ) as handle:
                handle.write(EVENTS)
            # An annotation publishes the poll immediately, without a background thread.
            routes["annotate"](CRAFTED, {"note": "change"})
            return [
                json.loads((await asyncio.wait_for(anext(messages), 2)).removeprefix("data: "))
                for _ in range(2)
            ]
        finally:
            await messages.aclose()

    events, run = asyncio.run(read_update())
    assert events["records"] == [{"type": "note", "t": 2}]
    assert run["row"]["name"] is None and run["row"]["note"] == "change"


def test_metric_steps_and_state(dashboard):
    routes, _ = dashboard(
        {
            "status.json": {"state": OBJECT},
            "declarations.json": {"primary": "loss", "metrics": {"loss": {"direction": "min"}}},
            "metrics/scalars.jsonl": lines({"step": HUGE, "t": 1, "m": {"loss": 1}}),
        }
    )
    compared = routes["compare_runs"](f"{CRAFTED},{GOOD}")
    row = compared["runs"][0]
    assert row["result"] is None and row["state"] == "unknown"
    metric = compared["metrics"][0]["values"][0]
    assert {"first_step", "last_step", "min_step", "max_step"}.isdisjoint(metric)
    assert compared["declared"]["metrics"]["loss"]["best"] == [{"value": 1.0, "step": None}, None]


@pytest.mark.parametrize(("recorded", "expected"), [(OBJECT, "unknown"), ("bogus", "bogus")])
def test_state_filter_and_detail(dashboard, recorded, expected):
    routes, _ = dashboard({"status.json": {"state": recorded}})
    listed = routes["runs"](state=expected, limit=200, offset=0)["runs"]
    assert [(r["id"], r["state"]) for r in listed] == [(CRAFTED, expected)]
    detail = routes["run_detail"](CRAFTED)
    assert detail["run"]["state"] == detail["status"]["state"] == expected


def test_failure_without_type_or_message_is_dropped(dashboard):
    status = {"state": "failed", "failure": {"type": OBJECT, "message": OBJECT, "extra": 1}}
    routes, live = dashboard({"status.json": status})
    detail = routes["run_detail"](CRAFTED)
    for row in (detail["run"], detail["status"], live["run"]["row"]):
        assert row["failure"] is None


def test_model_environment_keeps_null_fields(dashboard, store):
    routes, _ = dashboard(
        {
            "provenance.json": {"environment": {"name": OBJECT, "fingerprint": 7}},
            "checkpoints/manifest.jsonl": lines(CHECKPOINT),
            "checkpoints/a.pt": "x",
        }
    )
    good = runs_dir(store) / GOOD
    (good / "checkpoints").mkdir(parents=True)
    (good / "checkpoints" / "a.pt").write_text("x", encoding="utf-8", newline="\n")
    (good / "checkpoints" / "manifest.jsonl").write_text(
        lines(CHECKPOINT), encoding="utf-8", newline="\n"
    )
    registry.promote(RunReader(good), "sample")
    registry.promote(RunReader(runs_dir(store) / CRAFTED), "sample")
    environments = [v["lineage"]["environment"] for v in routes["models"]()[0]["versions"]]
    assert environments == [
        {"kind": None, "name": None, "python": None, "fingerprint": None},
        {"kind": None, "name": None, "python": None, "fingerprint": None},
    ]


def test_probe_requires_accuracy_and_chance(dashboard):
    record = {
        **MANIFEST,
        "kind": "probe",
        "data": {
            "probes": [
                {"layer": "fc1"},
                {"layer": "fc2", "accuracy": 0.8},
                {"layer": "fc3", "chance": 0.5},
                {"layer": "fc4", "accuracy": 0.9, "chance": 0.5},
            ]
        },
    }
    routes, _ = dashboard({"analysis/example.json": record})
    assert routes["run_analysis"](CRAFTED, "example")["data"] == {
        "probes": [{"layer": "fc4", "accuracy": 0.9, "chance": 0.5}]
    }


def test_representation_layer_clears_non_boolean_collapsed(dashboard):
    record = {
        **MANIFEST,
        "kind": "representation",
        "data": {
            "layers": [
                {"layer": "fc1", "dim": 8, "samples": 100, "collapsed": OBJECT},
                {"layer": "fc2", "dim": 8, "samples": 100, "collapsed": True},
                {"layer": "fc3", "dim": 8, "samples": 100, "collapsed": False},
                {"layer": "fc4", "dim": 8, "samples": 100},
            ]
        },
    }
    routes, _ = dashboard({"analysis/example.json": record})
    assert routes["run_analysis"](CRAFTED, "example")["data"] == {
        "layers": [
            {"layer": "fc1", "dim": 8, "samples": 100, "collapsed": None},
            {"layer": "fc2", "dim": 8, "samples": 100, "collapsed": True},
            {"layer": "fc3", "dim": 8, "samples": 100, "collapsed": False},
            {"layer": "fc4", "dim": 8, "samples": 100},
        ]
    }


@pytest.mark.parametrize(
    "data",
    [
        {"rows": [OBJECT, "a"], "cols": ["a"], "matrix": [[0.5]]},
        {"rows": ["a"], "cols": [OBJECT, "a"], "matrix": [[0.5]]},
    ],
)
def test_cka_clears_on_non_text_axis_label(dashboard, data):
    record = {**MANIFEST, "kind": "cka", "data": data}
    routes, _ = dashboard({"analysis/example.json": record})
    assert routes["run_analysis"](CRAFTED, "example")["data"] == {
        "rows": [],
        "cols": [],
        "matrix": [],
    }


def test_lineage_skips_declared_record_without_type():
    graph = {
        "run": {},
        "ancestry": {},
        "parents": [],
        "children": [],
        "inputs": {"declared": [{"file": "a.pt"}, {"type": "checkpoint", "file": "b.pt"}]},
        "outputs": {"checkpoints": [], "artifacts": [], "models": [], "analyses": []},
    }
    shown = server.dashboard.lineage(graph)
    assert shown["inputs"]["declared"] == [{"type": "checkpoint", "file": "b.pt"}]


def test_series_and_live_points(dashboard):
    routes, live = dashboard(SERIES)
    assert routes["run_metrics"](CRAFTED, max_points=100)["series"] == {
        "loss": {"step": [1], "t": [2], "value": [0.5]}
    }
    assert routes["run_system"](CRAFTED, max_points=100)["series"] == {
        "power": {"t": [2], "value": [3]}
    }
    assert live["scalars"]["records"] == [POINT]
    assert live["system"]["records"] == [{"t": 2, "m": {"power": 3}}]


def test_energy_uses_only_recorded_backend_and_interval(dashboard):
    routes, _ = dashboard(
        {
            "provenance.json": {
                "backend": BACKEND,
                "settings": {"capture": {"telemetry_interval": HUGE}},
            },
            "metrics/system.jsonl": lines(*[{"t": t, "m": {"gpu/power_w": 2}} for t in (1, 2)]),
        }
    )
    assert routes["run_energy"](CRAFTED)["account"]["used_gpu"] is None


def test_model_without_a_recorded_step(dashboard, store):
    routes, _ = dashboard(
        {"checkpoints/manifest.jsonl": lines({"file": "a.pt", "size": 1}), "checkpoints/a.pt": "x"}
    )
    registry.promote(RunReader(runs_dir(store) / CRAFTED), "sample")
    assert routes["models"]()[0]["versions"] == []


def test_queued_and_cancelled_job(dashboard, store):
    routes, _ = dashboard({})
    atomic_write_json(queue_dir(store) / f"{CRAFTED}.json", JOB)
    for job in (routes["queue_state"]()["jobs"][0], routes["queue_cancel"](CRAFTED)):
        assert job["created"] == 0 and job["request"]["backend"] is None
        assert job["request"]["command"] == [] and job["sweep"]["params"] == {}


def test_nested_ancestry(dashboard, store):
    routes, _ = dashboard(
        {
            "lineage.jsonl": lines(
                {"type": "run", "run_id": GOOD},
                {"type": "model", "name": OBJECT, "version": OBJECT},
            )
        }
    )
    root = runs_dir(store) / GOOD
    atomic_write_json(root / "run.json", {"id": GOOD, "name": OBJECT})
    atomic_write_json(root / "provenance.json", {"code": {"commit": 7}, "backend": BACKEND})
    parent, model = routes["run_lineage"](CRAFTED)["ancestry"]["parents"]
    assert parent["name"] is parent["backend"] is parent["commit"] is None
    assert model["name"] is None and "version" not in model


@pytest.fixture
def client(store, tmp_path):
    testclient = pytest.importorskip("fastapi.testclient")
    atomic_write_json(queue_dir(store) / f"{CRAFTED}.json", JOB)
    two_runs(
        store,
        tmp_path,
        {
            "run.json": {"name": OBJECT, "project": OBJECT, "tags": [OBJECT]},
            **SERIES,
            "events.jsonl": EVENTS,
            "metrics/timing.jsonl": lines(OBJECT, SAMPLE),
            "provenance.json": {
                "code": {"commit": 7},
                "command": {"argv": 7},
                "seed": {"value": True},
                "backend_sessions": [{"backend": BACKEND}],
            },
            "lineage.jsonl": lines({"type": "checkpoint", "sha256": 7}),
            "artifacts/manifest.jsonl": lines({"file": "a", "kind": OBJECT, "size": 1}),
            "checkpoints/manifest.jsonl": lines(CHECKPOINT),
            "checkpoints/a.pt": "x",
            "analysis/manifest.jsonl": lines(MANIFEST),
            "analysis/example.json": {**MANIFEST, "data": {"notes": [OBJECT]}},
        },
    )
    with testclient.TestClient(
        server.create_app(poll_interval=3600.0), base_url="http://127.0.0.1"
    ) as c:
        yield c


def test_http_runs(client):
    response = client.get("/api/runs")
    assert response.status_code == 200
    rows = {r["id"]: r for r in response.json()["runs"]}
    assert rows[GOOD]["name"] == "good"
    assert rows[CRAFTED]["name"] is rows[CRAFTED]["project"] is None


def test_http_projects(client):
    response = client.get("/api/projects")
    assert response.status_code == 200
    assert {p["project"] for p in response.json()} == {"survey", None}


def test_http_detail(client):
    response = client.get(f"/api/runs/{CRAFTED}")
    assert response.status_code == 200
    detail = response.json()
    assert detail["run"]["tags"] == ["imported"]
    assert detail["provenance"]["command"]["argv"] == []
    assert detail["artifacts"] == []
    assert [e["type"] for e in detail["events"]] == ["note", "imported"]


def test_http_annotations(client):
    response = client.post(f"/api/runs/{CRAFTED}/annotations", json={"note": "ok"})
    assert response.status_code == 200
    assert response.json()["tags"] == ["imported"]


def test_http_lineage(client):
    response = client.get(f"/api/runs/{CRAFTED}/lineage")
    assert response.status_code == 200
    graph = response.json()
    assert graph["ancestry"]["commit"] is None
    assert graph["inputs"]["declared"] == [{"type": "checkpoint"}]


def test_http_timing(client):
    response = client.get(f"/api/runs/{CRAFTED}/timing")
    assert response.status_code == 200
    assert response.json()["records"] == [SAMPLE]


def test_http_compare(client):
    response = client.get(f"/api/compare?runs={CRAFTED},{GOOD}")
    assert response.status_code == 200
    assert all(response.json()["runs"][0][k] is None for k in BACKEND)


def test_http_repro(client):
    response = client.get(f"/api/runs/{CRAFTED}/repro")
    assert response.status_code == 200
    assert response.json()["seed"] is None


def test_http_models(client, store):
    registry.promote(RunReader(runs_dir(store) / CRAFTED), "sample")
    response = client.get("/api/models")
    assert response.status_code == 200
    assert response.json()[0]["versions"][0]["lineage"]["commit"] is None


def test_http_analyses(client):
    response = client.get(f"/api/runs/{CRAFTED}/analysis")
    assert response.status_code == 200
    assert response.json()[0]["step"] is None


def test_http_analysis(client):
    response = client.get(f"/api/runs/{CRAFTED}/analysis/example")
    assert response.status_code == 200
    assert response.json()["data"]["notes"] == []


def test_http_metrics(client):
    response = client.get(f"/api/runs/{CRAFTED}/metrics")
    assert response.status_code == 200
    assert response.json()["series"]["loss"]["step"] == [1]


def test_http_system(client):
    response = client.get(f"/api/runs/{CRAFTED}/system")
    assert response.status_code == 200
    assert response.json()["series"]["power"]["t"] == [2]


def test_http_energy(client):
    response = client.get(f"/api/runs/{CRAFTED}/energy")
    assert response.status_code == 200
    assert response.json()["account"]["used_gpu"] is None


def test_http_queue(client):
    response = client.get("/api/queue")
    assert response.status_code == 200
    assert response.json()["jobs"][0]["request"]["command"] == []


def test_http_cancel(client):
    response = client.post(f"/api/queue/{CRAFTED}/cancel")
    assert response.status_code == 200
    assert response.json()["request"]["backend"] is None


def test_http_stream(client, store, monkeypatch):
    # TestClient buffers a response until it ends. Limit this connection to one poll.
    original = server.StreamingResponse

    async def one_poll(messages):
        try:
            yield await anext(messages)
            with (runs_dir(store) / CRAFTED / "events.jsonl").open(
                "a", encoding="utf-8", newline="\n"
            ) as handle:
                handle.write(EVENTS)
            annotate = next(r.endpoint for r in client.app.routes if r.name == "annotate")
            annotate(CRAFTED, {"note": "change"})
            yield await asyncio.wait_for(anext(messages), 2)
        finally:
            await messages.aclose()

    monkeypatch.setattr(
        server, "StreamingResponse", lambda messages, **kw: original(one_poll(messages), **kw)
    )
    response = client.get("/api/stream")
    assert response.status_code == 200
    message = json.loads(response.text.split("data: ")[1])
    assert message["records"] == [{"type": "note", "t": 2}]
