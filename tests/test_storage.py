"""Which checkpoints are kept, what a run takes on disk, and what a longer one would take."""

from __future__ import annotations

import json
import sys
import time

import pytest

import training_tracker as tt
from training_tracker import settings
from training_tracker._util import read_jsonl
from training_tracker.launcher import cli
from training_tracker.sdk.checkpoints import CheckpointManager
from training_tracker.store import RunReader, gc, retention
from training_tracker.store.usage import forecast, run_usage

DAY = 86400.0
# Lower is better: steps 1, 2 and 6 each beat every save before them.
LOSSES = {1: 0.9, 2: 0.5, 3: 0.7, 4: 0.6, 5: 0.55, 6: 0.4, 7: 0.45, 8: 0.5}


@pytest.fixture
def isolated(store, monkeypatch, tmp_path):
    monkeypatch.setenv("TT_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("TT_PROJECT_DIR", "")
    settings._forget()
    return store


def steps(manager: CheckpointManager) -> list[int]:
    return [entry["step"] for entry in manager.entries()]


def save_all(manager: CheckpointManager, losses: dict[int, float] = LOSSES) -> None:
    for step, loss in losses.items():
        # The suffix the names are checked against. Left to the default, it is .pt once any
        # collected test file has imported torch, as under `pixi run -e torch`.
        manager.save({"step": step}, step=step, metrics={"val": loss}, suffix=".pkl")


def run_tt(monkeypatch, capsys, *argv: str) -> str:
    monkeypatch.setattr(sys, "argv", ["tt", *argv])
    assert cli.main() in (0, None)
    return capsys.readouterr().out


# --- the rule --------------------------------------------------------------------------------


def test_every_nth_save_is_kept_beside_the_newest(tmp_path):
    manager = CheckpointManager(tmp_path, keep_last=1, keep_every=3)
    save_all(manager)
    assert steps(manager) == [3, 6, 8]
    assert sorted(path.name for path in tmp_path.glob("step-*")) == [
        f"step-{step:09d}.pkl" for step in (3, 6, 8)
    ]


def test_each_checkpoint_that_improved_is_kept(tmp_path):
    manager = CheckpointManager(tmp_path, keep_last=1, best_metric="val", keep_improved=True)
    save_all(manager)
    assert steps(manager) == [1, 2, 6, 8]
    higher = CheckpointManager(tmp_path / "max", keep_last=1, best_metric="val", mode="max")
    higher.configure(keep_improved=True)
    save_all(higher)
    # Higher is better: only the first save was ever the best so far.
    assert steps(higher) == [1, 8]


def test_without_the_new_options_nothing_changes(tmp_path):
    manager = CheckpointManager(tmp_path, keep_last=2, best_metric="val")
    save_all(manager)
    assert steps(manager) == [6, 7, 8]
    # Improved checkpoints need a metric to be judged by: without one, none is kept for it.
    blind = CheckpointManager(tmp_path / "blind", keep_last=1, keep_improved=True)
    save_all(blind)
    assert steps(blind) == [8]
    everything = CheckpointManager(tmp_path / "all", keep_last=0, keep_every=3)
    save_all(everything)
    assert steps(everything) == list(LOSSES)


def test_a_resumed_run_goes_on_counting_where_it_stopped(tmp_path):
    first = CheckpointManager(tmp_path, keep_last=1, keep_every=3, best_metric="val")
    first.configure(keep_improved=True)
    save_all(first, {step: LOSSES[step] for step in (1, 2, 3, 4)})
    assert steps(first) == [1, 2, 3, 4]
    # A new process: what was the third save, and what the best so far was, comes from the
    # manifest, where the lines of deleted checkpoints stay.
    second = CheckpointManager(
        tmp_path, keep_last=1, keep_every=3, best_metric="val", keep_improved=True
    )
    save_all(second, {step: LOSSES[step] for step in (5, 6, 7, 8)})
    assert steps(second) == [1, 2, 3, 6, 8]
    # A step saved again is judged by its newest save: the ninth save is a third one.
    second.save({"step": 8}, step=8, metrics={"val": 0.5})
    assert steps(second) == [1, 2, 3, 6, 8]
    second.save({"step": 9}, step=9, metrics={"val": 0.6})
    assert steps(second) == [1, 2, 3, 6, 8, 9]


def test_the_policy_is_noted_in_the_manifest_and_bad_values_are_refused(tmp_path):
    manager = CheckpointManager(tmp_path).configure(keep_every=5, keep_improved=True)
    manager.save({}, step=1)
    notes = [r["policy"] for r in read_jsonl(tmp_path / "manifest.jsonl") if "policy" in r]
    assert notes == [
        {
            "keep_last": 3,
            "best_metric": None,
            "mode": "min",
            "keep_every": 5,
            "keep_improved": True,
        }
    ]
    with pytest.raises(ValueError, match="keep_every"):
        manager.configure(keep_every=-1)


@pytest.mark.parametrize(
    ("total", "last", "every", "expected"),
    [(100, 3, 0, 3), (100, 3, 10, 12), (100, 0, 10, 100), (2, 3, 0, 2), (30, 1, 10, 3)],
)
def test_counting_what_a_planned_run_keeps(total, last, every, expected):
    assert retention.count_kept(total, last, every) == expected


def test_the_count_agrees_with_what_a_run_really_keeps(tmp_path):
    for last, every in ((1, 0), (2, 3), (3, 4), (1, 1)):
        manager = CheckpointManager(tmp_path / f"{last}-{every}", keep_last=last, keep_every=every)
        save_all(manager, {step: 1.0 for step in range(1, 12)})
        assert len(manager.entries()) == retention.count_kept(11, last, every)


def test_the_settings_reach_the_run(isolated, tmp_path, monkeypatch):
    (tmp_path / "tt.toml").write_text(
        "[checkpoints]\nkeep_last = 1\nkeep_every = 2\nkeep_improved = true\n", encoding="utf-8"
    )
    monkeypatch.setenv("TT_PROJECT_DIR", str(tmp_path))
    settings._forget()
    run = tt.init(project="p", config={}, argv=[])
    assert (run.checkpoints.keep_every, run.checkpoints.keep_improved) == (2, True)
    run.finish()


# --- tt gc -----------------------------------------------------------------------------------


def test_a_cleanup_leaves_what_the_run_was_set_to_keep(isolated):
    run = tt.init(project="p", name="history", config={}, argv=[])
    run.checkpoints.configure(keep_last=2, keep_every=3, best_metric="val", keep_improved=True)
    save_all(run.checkpoints)
    run.finish()
    reader = RunReader(run.dir)
    assert [entry["step"] for entry in reader.checkpoints()] == [1, 2, 3, 6, 7, 8]

    (planned,) = gc.plan(isolated, at=time.time() + 20 * DAY)["runs"]
    kept = {int(item["file"][5:14]): item["why"] for item in planned["kept"]}
    assert kept == {
        8: "newest",
        6: "best",
        3: "the run keeps one of every few",
        1: "improved when saved",
        2: "improved when saved",
    }
    # Step 7 was kept during training only for being one of the newest two.
    assert [item["step"] for item in planned["checkpoints"]] == [7]


def test_a_cleanup_of_a_run_without_those_settings_is_as_before(isolated):
    run = tt.init(project="p", name="plain", config={}, argv=[])
    run.checkpoints.configure(keep_last=0, best_metric="val")
    save_all(run.checkpoints)
    run.finish()
    (planned,) = gc.plan(isolated, at=time.time() + 20 * DAY)["runs"]
    assert {item["why"] for item in planned["kept"]} == {"newest", "best"}
    assert len(planned["checkpoints"]) == 6


# --- sizes -----------------------------------------------------------------------------------


def make_run(name: str = "r") -> RunReader:
    run = tt.init(project="p", name=name, config={}, argv=[])
    run.checkpoints.configure(keep_last=2, best_metric="val")
    for step, loss in LOSSES.items():
        run.log({"loss": loss}, step=step)
        run.checkpoints.save({"weights": "x" * 1000}, step=step, metrics={"val": loss})
    run.finish()
    reader = RunReader(run.dir)
    reader.paths.stdout.write_text("a line of output\n" * 10, encoding="utf-8")
    return reader


def test_usage_adds_up_to_the_run_directory(isolated):
    reader = make_run()
    usage = run_usage(reader)
    assert usage["total"] == gc.tree_size(reader.paths.root)
    assert usage["total"] == sum(usage[part] for part in usage if part != "total")
    present = reader.checkpoints()
    manifest = reader.paths.checkpoint_manifest.stat().st_size
    assert usage["checkpoints"] == sum(entry["size"] for entry in present) + manifest
    assert usage["logs"] >= 170 and usage["metrics"] > 0


def test_a_forecast_counts_the_checkpoints_the_policy_keeps(isolated):
    reader = make_run()
    size = max(entry["size"] for entry in reader.checkpoints())
    usage = run_usage(reader)
    planned = forecast(reader, 80, keep_every=10)
    # The run's own policy, with every tenth added: the newest 2, 8 tenths (80 is both), the best.
    assert planned["policy"] == {"keep_last": 2, "keep_every": 10, "keep_improved": False}
    assert planned["checkpoints_kept"] == 10
    assert planned["parts"]["checkpoints"] == 10 * size
    assert planned["every_checkpoint"] == 80 * size
    # Ten times the saves: ten times the metrics and logs, the same artifacts.
    assert planned["parts"]["metrics"] == round(usage["metrics"] * 10)
    assert planned["parts"]["logs"] == round(usage["logs"] * 10)
    assert planned["parts"]["artifacts"] == usage["artifacts"]
    assert planned["total"] == sum(planned["parts"].values())
    assert forecast(reader, 80, keep_last=0)["checkpoints_kept"] == 80
    assert forecast(reader, 80, checkpoint_bytes=10**9)["parts"]["checkpoints"] == 3 * 10**9


def test_a_forecast_of_improved_checkpoints_says_what_it_assumes(isolated):
    reader = make_run()
    planned = forecast(reader, 80, keep_improved=True)
    # Three of the eight saves improved: 30 of 80, beside the newest two and the best.
    assert planned["checkpoints_kept"] == 2 + 1 + 30
    assert "3 of this run's 8 saves improved" in planned["notes"][0]
    assert "upper figure" in planned["notes"][0]


def test_a_forecast_needs_a_checkpoint_size_from_somewhere(isolated):
    run = tt.init(project="p", name="bare", config={}, argv=[])
    run.finish()
    reader = RunReader(run.dir)
    with pytest.raises(ValueError, match="no checkpoint to take a size from"):
        forecast(reader, 10)
    planned = forecast(reader, 10, checkpoint_bytes=1000)
    assert planned["parts"]["checkpoints"] == 3 * 1000
    assert "not scaled" in planned["notes"][0]
    with pytest.raises(ValueError, match="1 or more"):
        forecast(reader, 0)


# --- the commands ----------------------------------------------------------------------------


def test_tt_storage_prints_the_parts_and_a_forecast(isolated, monkeypatch, capsys):
    reader = make_run("sized")
    out = run_tt(monkeypatch, capsys, "storage", "sized")
    assert out.splitlines()[0] == reader.id
    assert "3 kept of 8 saved" in out and "total" in out and "A run like this" not in out

    out = run_tt(monkeypatch, capsys, "storage", "sized", "--saves", "80", "--keep-every", "10")
    assert "A run like this with 80 saves, keeping the newest 2, one of every 10" in out
    assert "10 kept" in out and "times 80/8" in out
    assert "Keeping every checkpoint would take" in out

    out = run_tt(
        monkeypatch, capsys, "storage", "sized", "--saves", "50", "--keep-last", "0",
        "--checkpoint-size", "1.5GB", "--json",
    )  # fmt: skip
    report = json.loads(out)
    assert report["usage"] == run_usage(reader)
    assert report["checkpoints"] == {"kept": 3, "saved": 8}
    assert report["forecast"]["parts"]["checkpoints"] == 50 * 1_500_000_000


def test_tt_storage_says_what_is_missing(isolated, monkeypatch, capsys):
    run = tt.init(project="p", name="bare", config={}, argv=[])
    run.finish()
    monkeypatch.setattr(sys, "argv", ["tt", "storage", "bare", "--saves", "10"])
    with pytest.raises(SystemExit, match="--checkpoint-size"):
        cli.main()
    monkeypatch.setattr(sys, "argv", ["tt", "storage", "bare", "--checkpoint-size", "big"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "write it like 120MB" in capsys.readouterr().err


def test_tt_show_reports_the_storage(isolated, monkeypatch, capsys):
    reader = make_run("shown")
    out = run_tt(monkeypatch, capsys, "show", "shown")
    assert "\nstorage\n" in out and "MB on disk" in out
    payload = json.loads(run_tt(monkeypatch, capsys, "show", "shown", "--json"))
    assert payload["storage"] == run_usage(reader)
