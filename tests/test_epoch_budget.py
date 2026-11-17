"""An epoch budget stops a run at the end of an epoch, and a run records the part of its data
it trained on."""

from __future__ import annotations

import sys

import training_tracker as tt
from training_tracker.launcher.supervisor import LaunchRequest, launch
from training_tracker.store.compare import compare, runs_sharing
from training_tracker.store.reader import RunReader


def test_a_run_with_a_budget_stops_at_the_end_of_that_epoch(store, monkeypatch):
    monkeypatch.setenv("TT_EPOCH_BUDGET", "3")
    run = tt.init(project="p", config={}, argv=[])
    assert run.should_stop(at="epoch", epoch=1) is False
    assert run.should_stop(at="epoch", epoch=2) is False
    assert run.should_stop() is False, "a budget is not a stop between steps"
    assert run.should_stop(at="epoch", epoch=3) is True
    assert run.should_stop(at="epoch", epoch=3) is True, "asked again in the same epoch"
    run.finish()
    reader = RunReader(run.dir)
    assert reader.status()["state"] == "stopped" and reader.status()["epochs"] == 3
    reached = [e for e in reader.events() if e["type"] == "budget_reached"]
    assert [(e["epoch"], e["budget"]) for e in reached] == [(3, 3)]


def test_without_a_budget_the_epochs_are_recorded_and_nothing_stops(store, monkeypatch):
    run = tt.init(project="p", config={}, argv=[])
    assert all(run.should_stop(at="epoch", epoch=done) is False for done in (1, 2, 3, 4))
    run.finish()
    reader = RunReader(run.dir)
    assert reader.status()["state"] == "finished" and reader.status()["epochs"] == 4
    assert not [e for e in reader.events() if e["type"] == "budget_reached"]

    # A script that does not say its epoch records none, as before.
    monkeypatch.setenv("TT_HOME", str(store))
    other = tt.init(project="p", config={}, argv=[])
    assert other.should_stop(at="epoch") is False
    other.finish()
    assert "epochs" not in RunReader(other.dir).status()


def test_a_budget_the_script_cannot_see_is_said_once(store, monkeypatch, capsys):
    monkeypatch.setenv("TT_EPOCH_BUDGET", "2")
    run = tt.init(project="p", config={}, argv=[])
    assert run.should_stop(at="epoch") is False
    assert run.should_stop(at="epoch") is False
    run.finish()
    said = capsys.readouterr().err
    assert said.count("cannot tell when it is reached: pass epoch=") == 1
    assert RunReader(run.dir).status()["state"] == "finished"


def test_a_budget_that_is_not_a_positive_number_is_no_budget(store, monkeypatch):
    for text in ("0", "-2", "soon", ""):
        monkeypatch.setenv("TT_EPOCH_BUDGET", text)
        run = tt.init(project="p", config={}, argv=[])
        assert run.should_stop(at="epoch", epoch=5) is False, text
        run.finish()


def test_the_launcher_gives_the_budget_to_the_run_it_names_and_to_no_other(
    store, tmp_path, monkeypatch
):
    script = tmp_path / "show.py"
    script.write_text(
        "import os\nprint('budget:', os.environ.get('TT_EPOCH_BUDGET'))\n", encoding="utf-8"
    )
    command = [sys.executable, str(script)]
    # One in the caller's environment is not handed down: a budget is for one launch.
    monkeypatch.setenv("TT_EPOCH_BUDGET", "9")
    plain = launch(LaunchRequest(command=command, echo=False))
    assert "budget: None" in RunReader(plain.run_dir).log_tail("stdout")
    budgeted = launch(LaunchRequest(command=command, echo=False, epoch_budget=4))
    assert "budget: 4" in RunReader(budgeted.run_dir).log_tail("stdout")


def _run_on(selection: dict | None, name: str) -> RunReader:
    run = tt.init(project="p", name=name, config={"lr": 0.1}, argv=[])
    if selection:
        run.data_selection("train", **selection)
    run.log({"loss": 1.0}, step=1)
    run.finish()
    return RunReader(run.dir)


def test_a_run_on_part_of_its_data_does_not_pass_for_a_run_on_all_of_it(store):
    tenth = {"kind": "subset", "examples": 67, "of": 670, "seed": 0, "stratified": True}
    whole = _run_on(None, "whole")
    part = _run_on(tenth, "part")
    same_part = _run_on(tenth, "same-part")
    other_seed = _run_on({**tenth, "seed": 1}, "other-seed")

    recorded = part.provenance()["data_selection"]["train"]
    assert recorded == {"kind": "subset", "examples": 67, "of": 670, "seed": 0, "stratified": True}
    assert runs_sharing(part, [whole, same_part, other_seed], ["data"]) == [same_part]
    assert runs_sharing(whole, [part], ["data"]) == []

    result = compare([whole, part])
    assert "data" in result["what_changed"]
    (row,) = [row for row in result["provenance"]["data"] if row["key"] == "train.selection"]
    assert row["values"] == [None, "subset: 67 of 670, seed 0, stratified True"]
    assert row["differs"] is True
