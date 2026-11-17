"""Regression coverage for resume history and checkpoint cautions."""

import json

import pytest

import training_tracker as tt
from training_tracker.launcher.cli import main
from training_tracker.sdk import run as run_module
from training_tracker.sdk.checkpoints import CheckpointManager
from training_tracker.store import RunReader
from training_tracker.store.compare import compare
from training_tracker.store.reader import drop_superseded


@pytest.fixture
def fake_store(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_HOME", str(tmp_path))
    for key in ("TT_RUN_DIR", "TT_RESUME", "TT_RESUME_FROM", "TT_SUPERVISED"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(run_module.prov, "capture", lambda **kw: ({"settings": {}}, None))
    monkeypatch.setattr(run_module.prov, "environment_info", lambda: {})
    monkeypatch.setattr(run_module.Run, "_start", lambda self: None)
    yield
    if run_module.active_run() is not None:
        run_module.active_run().finish()


def test_config_resume_caution(fake_store, monkeypatch):
    run = tt.init(project="p", config={"optim": {"lr": 0.001}, "api_key": None}, argv=[])
    run.checkpoints.save({}, step=4)
    run.finish()
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    # A made-up value: the test checks that it is written down as `<redacted>`.
    changed = {"optim": {"lr": 0.01}, "api_key": "private-value"}  # pragma: allowlist secret
    resumed = tt.init(project="p", config=changed, argv=[])
    resumed.finish()
    monkeypatch.delenv("TT_RESUME_FROM")
    other = tt.init(project="p", argv=[])
    other.finish()
    reader = RunReader(run.dir)
    event = next(e for e in reader.events() if e["type"] == "config_changed_on_resume")
    assert event["from_step"] == 4
    assert event["changes"] == {
        "optim.lr": {"stored": 0.001, "new": 0.01},
        "api_key": {"stored": None, "new": "<redacted>"},
    }
    assert reader.config()["optim"]["lr"] == 0.001
    caution = next(
        c
        for c in compare([reader, RunReader(other.dir)])["cautions"]
        if c["kind"] == "config_changed_on_resume"
    )
    assert caution["run"] == run.id and "optim.lr" in caution["text"]


def test_checkpoint_time_preserves_evaluation(fake_store, monkeypatch):
    run = tt.init(project="p", argv=[])
    run.log({"val/loss": 0.5}, step=4)
    run.checkpoints.save({}, step=4)
    checkpoint_time = run.checkpoints.entries()[-1]["t"]
    run.log({"loss": 0.4}, step=4)
    run.log({"loss": 0.3}, step=5)
    run.finish()
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = tt.init(project="p", argv=[])
    resumed.finish()
    reader = RunReader(run.dir)
    event = next(e for e in reader.events() if e["type"] == "resume")
    assert event["checkpoint_t"] == checkpoint_time
    assert "val/loss" in reader.series()
    assert "loss" not in reader.series()


def test_legacy_resume_still_drops_checkpoint_step():
    points = [{"t": 1, "step": 4}, {"t": 3, "step": 4}]
    assert drop_superseded(points, [{"type": "resume", "t": 2, "from_step": 4}]) == points[1:]
    assert (
        drop_superseded(points, [{"type": "resume", "t": 2, "from_step": 4, "checkpoint_t": 1}])
        == points
    )


def test_nonfinite_caution(fake_store):
    run = tt.init(project="p", argv=[])
    run.log({"loss": float("nan")}, step=7)
    run.log({"loss": float("inf"), "accuracy": float("nan")}, step=9)
    run.finish()
    healthy = tt.init(project="p", argv=[])
    healthy.log({"loss": 1}, step=7)
    healthy.finish()
    cautions = compare([RunReader(run.dir), RunReader(healthy.dir)])["cautions"]
    caution = next(c for c in cautions if c["kind"] == "nonfinite_metric")
    assert caution["run"] == run.id
    assert "loss" in caution["text"] and "7" in caution["text"]
    assert "accuracy" in caution["text"] and "9" in caution["text"]
    assert sum(c["kind"] == "nonfinite_metric" for c in cautions) == 1


def test_show_and_compare_json_stay_strict_json_with_nonfinite_metrics(fake_store, capsys):
    run = tt.init(project="p", argv=[])
    run.log({"loss": float("nan"), "accuracy": float("inf")}, step=1)
    run.finish()
    healthy = tt.init(project="p", argv=[])
    healthy.log({"loss": 1.0}, step=1)
    healthy.finish()

    def refuse(constant):
        raise AssertionError(f"bare {constant} in the output")

    for command in (["show", run.id, "--json"], ["compare", run.id, healthy.id, "--json"]):
        assert main(command) == 0
        text = capsys.readouterr().out
        json.loads(text, parse_constant=refuse)  # a strict parser has no NaN or Infinity
        assert '"last": null' in text


@pytest.mark.parametrize("best_metric", [None, "val/loss"])
def test_recency_warning_once_across_resume(tmp_path, monkeypatch, best_metric):
    events, warnings = [], []
    monkeypatch.setattr("training_tracker.sdk.checkpoints.warn", warnings.append)

    def event(kind, **fields):
        events.append((kind, fields))

    for steps in ([1, 2, 3], [4, 5]):
        manager = CheckpointManager(tmp_path, on_event=event, keep_last=1, best_metric=best_metric)
        for step in steps:
            manager.save({}, step=step, metrics={"val/loss": step})
    notices = [e for e in events if e[0] == "checkpoint_recency_only"]
    assert len(notices) == len(warnings) == (1 if best_metric is None else 0)
    if notices:
        assert "checkpoints.best_metric" in notices[0][1]["message"]
        assert "checkpoints.best_metric" in warnings[0]
