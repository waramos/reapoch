"""Metric and task declarations: SDK writing, store reading, best values and compare."""

from __future__ import annotations

import json
import math

import pytest

import training_tracker as tt
import training_tracker.sdk.run as run_module
from training_tracker._util import atomic_write_json
from training_tracker.store import RunReader, validate_run_dir
from training_tracker.store.compare import compare
from training_tracker.store.declarations import best, load


def _make_run(name: str = "demo", argv: list[str] | None = None) -> tt.Run:
    return tt.init(project="proj", name=name, argv=[] if argv is None else argv)


def test_undeclared_run_writes_no_declarations_file(store):
    run = _make_run()
    run.log({"loss": 1.0}, step=0)
    run.finish()
    assert not run.paths.declarations_json.exists()
    assert validate_run_dir(run.dir) == []


def test_declare_metric_and_task_write_exact_json_and_truncate(store):
    run = _make_run()
    run.declare_task("segmentation")
    run.declare_metric(
        "val/dice",
        "max",
        split="val",
        primary=True,
        reduction="mean over validation slices",
        unit="%",
    )
    run.finish()

    raw = json.loads(run.paths.declarations_json.read_text(encoding="utf-8"))
    assert raw == {
        "schema": 1,
        "task": "segmentation",
        "primary": "val/dice",
        "metrics": {
            "val/dice": {
                "direction": "max",
                "split": "val",
                "reduction": "mean over validation slices",
                "unit": "%",
            }
        },
    }
    assert validate_run_dir(run.dir) == []

    second = _make_run("long")
    second.declare_task("x" * 100)
    second.declare_metric(
        "train/loss",
        "min",
        split="train",
        reduction="r" * 250,
        unit="u" * 250,
    )
    second.finish()
    long_raw = json.loads(second.paths.declarations_json.read_text(encoding="utf-8"))
    assert len(long_raw["task"]) == 80
    assert len(long_raw["metrics"]["train/loss"]["reduction"]) == 200
    assert len(long_raw["metrics"]["train/loss"]["unit"]) == 200


@pytest.mark.parametrize("bad_direction", ["up", "higher", "", None, 1])
def test_declare_metric_rejects_invalid_direction(store, bad_direction):
    run = _make_run()
    with pytest.raises(ValueError, match="direction"):
        run.declare_metric("val/loss", bad_direction)  # type: ignore[arg-type]
    run.finish()
    assert not run.paths.declarations_json.exists()


@pytest.mark.parametrize("bad_split", ["dev", "validation", "", 1])
def test_declare_metric_rejects_invalid_split(store, bad_split):
    run = _make_run()
    with pytest.raises(ValueError, match="split"):
        run.declare_metric("val/loss", "min", split=bad_split)  # type: ignore[arg-type]
    run.finish()
    assert not run.paths.declarations_json.exists()


@pytest.mark.parametrize("split", ["train", "val", "test", None])
def test_declare_metric_accepts_all_valid_splits(store, split):
    run = _make_run()
    run.declare_metric("m", "min", split=split)
    run.finish()
    assert load(RunReader(run.dir))["metrics"]["m"]["split"] == split


@pytest.mark.parametrize("bad_text", ["", "   ", None])
def test_declare_rejects_empty_names_and_tasks(store, bad_text):
    run = _make_run()
    with pytest.raises(ValueError, match="metric name"):
        run.declare_metric(bad_text, "min")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="task"):
        run.declare_task(bad_text)  # type: ignore[arg-type]
    run.finish()
    assert not run.paths.declarations_json.exists()


def test_declaring_same_thing_twice_changes_nothing(store, monkeypatch):
    run = _make_run()
    run.declare_task("classification")
    run.declare_metric("val/acc", "max", split="val", primary=True, unit="%")
    before = run.paths.declarations_json.read_text(encoding="utf-8")

    writes = []
    real_write = run_module.atomic_write_json

    def spy_write(path, obj):
        writes.append(path)
        return real_write(path, obj)

    monkeypatch.setattr(run_module, "atomic_write_json", spy_write)
    run.declare_task("classification")
    run.declare_metric("val/acc", "max", split="val", primary=True, unit="%")
    assert writes == []
    assert run.paths.declarations_json.read_text(encoding="utf-8") == before
    run.finish()
    assert "metric_redeclared" not in [e["type"] for e in RunReader(run.dir).events()]


def test_redeclaring_direction_takes_effect_and_records_event(store):
    run = _make_run()
    run.declare_metric("val/score", "min", split="val")
    run.declare_metric("val/score", "max", split="val")
    run.finish()

    reader = RunReader(run.dir)
    loaded = load(reader)
    assert loaded["metrics"]["val/score"]["direction"] == "max"
    events = [e for e in reader.events() if e.get("type") == "metric_redeclared"]
    assert len(events) == 1
    assert events[0]["key"] == "val/score"
    assert events[0]["previous"] == "min"
    assert events[0]["current"] == "max"


def test_second_primary_replaces_first_and_non_primary_keeps_it(store):
    run = _make_run()
    run.declare_metric("val/loss", "min", primary=True)
    run.declare_metric("val/dice", "max", primary=True)
    run.declare_metric("train/loss", "min")
    run.finish()

    loaded = load(RunReader(run.dir))
    assert loaded["primary"] == "val/dice"
    assert set(loaded["metrics"]) == {"val/loss", "val/dice", "train/loss"}


def test_write_oserror_warns_without_raising(store, monkeypatch, capsys):
    run = _make_run()

    def broken_write(path, obj):
        raise OSError("disk full")

    monkeypatch.setattr(run_module, "atomic_write_json", broken_write)
    run.declare_task("regression")
    run.declare_metric("val/mae", "min")
    err = capsys.readouterr().err
    assert "could not write declarations" in err
    run.finish()


def test_declarations_survive_resume(store, monkeypatch):
    run = _make_run()
    run.declare_task("segmentation")
    run.declare_metric("val/dice", "max", split="val", primary=True, unit="%")
    run.checkpoints.save({"w": 1}, step=2)
    run.finish(status="failed")

    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = _make_run()
    assert resumed.id == run.id and resumed.resumed
    assert resumed.paths.declarations_json.is_file()

    # Repeating an earlier declaration after resume must not record a redeclaration.
    resumed.declare_metric("val/dice", "max", split="val", primary=True, unit="%")
    resumed.declare_metric("val/loss", "min", split="val")
    resumed.finish()

    reader = RunReader(run.dir)
    loaded = load(reader)
    assert loaded["task"] == "segmentation"
    assert loaded["primary"] == "val/dice"
    assert set(loaded["metrics"]) == {"val/dice", "val/loss"}
    assert "metric_redeclared" not in [e["type"] for e in reader.events()]


def test_load_missing_malformed_and_checkpoint_policy(store):
    plain = _make_run("plain")
    plain.finish()
    assert load(RunReader(plain.dir)) == {"task": None, "primary": None, "metrics": {}}

    bad = _make_run("bad")
    bad.finish()
    bad.paths.declarations_json.write_text("{not valid json", encoding="utf-8")
    assert load(RunReader(bad.dir)) == {"task": None, "primary": None, "metrics": {}}

    bad.paths.declarations_json.write_text("[1, 2, 3]", encoding="utf-8")
    assert load(RunReader(bad.dir)) == {"task": None, "primary": None, "metrics": {}}

    # Checkpoint policy in manifest supplies direction when file does not declare it.
    ckpt_run = _make_run("ckpt")
    ckpt_run.checkpoints.configure(best_metric="val/acc", mode="max")
    ckpt_run.checkpoints.save({"w": 1}, step=1, metrics={"val/acc": 0.7})
    ckpt_run.finish()
    ckpt_loaded = load(RunReader(ckpt_run.dir))
    assert ckpt_loaded["task"] is None and ckpt_loaded["primary"] is None
    assert ckpt_loaded["metrics"] == {
        "val/acc": {
            "direction": "max",
            "split": None,
            "reduction": None,
            "unit": None,
            "source": "checkpoint policy",
        }
    }

    # Explicit declaration wins over checkpoint policy for the same metric.
    override = _make_run("override")
    override.checkpoints.configure(best_metric="val/score", mode="min")
    override.checkpoints.save({"w": 1}, step=1, metrics={"val/score": 0.5})
    override.declare_metric("val/score", "max", split="val")
    override.finish()
    override_loaded = load(RunReader(override.dir))
    assert override_loaded["metrics"]["val/score"]["direction"] == "max"
    assert override_loaded["metrics"]["val/score"]["source"] == "declared"

    # Provenance settings fallback when checkpoint manifest has no policy entry.
    prov_run = _make_run("prov")
    prov_run.finish()
    prov_reader = RunReader(prov_run.dir)
    provenance = prov_reader.provenance()
    provenance["settings"] = {"checkpoints": {"best_metric": "val/mae", "mode": "min"}}
    atomic_write_json(prov_reader.paths.provenance_json, provenance)
    assert load(prov_reader)["metrics"]["val/mae"]["source"] == "checkpoint policy"
    assert load(prov_reader)["metrics"]["val/mae"]["direction"] == "min"


def test_best_min_max_nan_tie_and_undeclared(store):
    run = _make_run()
    run.declare_metric("loss", "min")
    run.declare_metric("acc", "max")
    run.declare_metric("only_nan", "min")
    for step, value in enumerate([1.0, math.nan, 0.2, 0.2, 0.5]):
        run.log({"loss": value}, step=step)
    for step, value in enumerate([0.4, math.inf, 0.9, 0.9, 0.7]):
        run.log({"acc": value, "mystery": 10.0 - step}, step=step)
    run.log({"only_nan": math.nan}, step=0)
    run.finish()

    reader = RunReader(run.dir)
    assert best(reader, "loss") == {
        "value": 0.2,
        "step": 2,
        "direction": "min",
        "source": "declared",
    }
    assert best(reader, "acc") == {
        "value": 0.9,
        "step": 2,
        "direction": "max",
        "source": "declared",
    }
    assert best(reader, "only_nan") is None
    assert best(reader, "mystery") is None


def test_compare_declared_agreement_conflict_and_undeclared(store):
    # Two runs that agree on task, primary, and direction.
    r1 = _make_run("agree-1")
    r1.declare_task("segmentation")
    r1.declare_metric("val/dice", "max", split="val", primary=True, unit="%")
    r1.log({"val/dice": 0.7}, step=0)
    r1.log({"val/dice": 0.8}, step=1)
    r1.finish()

    r2 = _make_run("agree-2")
    r2.declare_task("segmentation")
    r2.declare_metric("val/dice", "max", split="val", primary=True, unit="%")
    r2.log({"val/dice": 0.9}, step=0)
    r2.log({"val/dice": 0.85}, step=1)
    r2.finish()

    agreed = compare([RunReader(r1.dir), RunReader(r2.dir)])
    assert agreed["declared"] == {
        "task": ["segmentation", "segmentation"],
        "primary": ["val/dice", "val/dice"],
        "metrics": {
            "val/dice": {
                "directions": ["max", "max"],
                "sources": ["declared", "declared"],
                "splits": ["val", "val"],
                "reductions": [None, None],
                "best": [{"value": 0.8, "step": 1}, {"value": 0.9, "step": 0}],
                "best_run": r2.id,
                "excluded": [],
            }
        },
    }
    assert not [c for c in agreed["cautions"] if c["section"] == "declared"]

    # Two runs that declare opposite directions for the same metric.
    c1 = _make_run("conflict-1")
    c1.declare_metric("val/score", "min")
    c1.log({"val/score": 0.2}, step=0)
    c1.finish()

    c2 = _make_run("conflict-2")
    c2.declare_metric("val/score", "max")
    c2.log({"val/score": 0.9}, step=0)
    c2.finish()

    conflicted = compare([RunReader(c1.dir), RunReader(c2.dir)])
    metric_entry = conflicted["declared"]["metrics"]["val/score"]
    assert metric_entry["directions"] == ["min", "max"]
    assert metric_entry["best_run"] is None
    assert metric_entry["best"] == [{"value": 0.2, "step": 0}, {"value": 0.9, "step": 0}]
    conflict_cautions = [c for c in conflicted["cautions"] if c["section"] == "declared"]
    assert [c["kind"] for c in conflict_cautions] == ["direction_conflict"]
    assert all(set(c) == {"run", "section", "kind", "text"} for c in conflict_cautions)

    # One run declares regression + val/mae; the other declares nothing.
    reg = _make_run("reg")
    reg.declare_task("regression")
    reg.declare_metric("val/mae", "min", split="val", primary=True)
    reg.log({"val/mae": 0.4}, step=0)
    reg.finish()

    plain = _make_run("plain")
    plain.log({"val/mae": 0.1, "unlisted": 5.0}, step=0)
    plain.finish()

    mixed = compare([RunReader(reg.dir), RunReader(plain.dir)])
    assert mixed["declared"] == {
        "task": ["regression", None],
        "primary": ["val/mae", None],
        "metrics": {
            "val/mae": {
                "directions": ["min", None],
                "sources": ["declared", None],
                "splits": ["val", None],
                "reductions": [None, None],
                "best": [{"value": 0.4, "step": 0}, None],
                "best_run": None,
                "excluded": [],
            }
        },
    }
    assert "unlisted" not in mixed["declared"]["metrics"]
    mixed_kinds = {c["kind"] for c in mixed["cautions"] if c["section"] == "declared"}
    assert mixed_kinds == {"task_differs", "primary_differs", "undeclared_metric"}


@pytest.mark.parametrize("direction, expected", [("max", 44.014), ("min", 40.0)])
def test_listing_result_uses_declared_best(store, direction, expected):
    from training_tracker.launcher.cli import _headline
    from training_tracker.store.compare import summarize

    run = _make_run()
    run.log({"val/chrf": 40.0}, step=0)
    reader = RunReader(run.dir)
    assert summarize(reader)["result"] is None
    run.declare_metric("val/chrf", direction, primary=True)
    run.log({"val/chrf": 44.014}, step=1)
    run.log({"val/chrf": 42.0}, step=2)
    run.finish()
    result = summarize(reader)["result"]
    assert result == _headline(reader)
    assert result["metric"] == "val/chrf"
    assert result["value"] == expected
