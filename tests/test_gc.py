"""`tt gc`: what a cleanup keeps, what it removes, and what it refuses to touch."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pytest

import training_tracker as tt
from training_tracker import settings
from training_tracker._util import atomic_write_json, read_json, read_jsonl
from training_tracker.launcher import gc_cli
from training_tracker.paths import runs_dir, trash_dir
from training_tracker.sdk.checkpoints import CheckpointManager
from training_tracker.store import RunReader, gc

DAY = 86400.0
LOSSES = {1: 0.9, 2: 0.2, 3: 0.5, 4: 0.4, 5: 0.6}
# Given to every save whose name a test checks. Left to the default, a checkpoint ends in .pt
# once torch is imported, and pytest imports every test file it collects before running any.
SUFFIX = ".pkl"


def make_run(name, project="p", losses=LOSSES, finish=True, metric="val/loss"):
    """A run with one checkpoint per step, none of them pruned by the run itself."""
    run = tt.init(project=project, name=name, config={}, argv=[])
    run.checkpoints.configure(keep_last=0)
    for step, loss in losses.items():
        run.checkpoints.save(
            {"step": step, "name": name}, step=step, metrics={metric: loss}, suffix=SUFFIX
        )
    if finish:
        run.finish()
    return RunReader(run.dir)


def files(reader):
    return sorted(path.name for path in reader.paths.checkpoints_dir.glob("step-*"))


def name_of(step):
    return f"step-{step:09d}{SUFFIX}"


def later(days):
    """A time this many days after now, from which a cleanup can be judged."""
    import time

    return time.time() + days * DAY


@pytest.fixture
def isolated(store, monkeypatch, tmp_path):
    monkeypatch.setenv("TT_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("TT_PROJECT_DIR", "")
    settings._forget()
    return store


# --- what is kept -----------------------------------------------------------------------


def test_a_plan_keeps_the_newest_and_the_best_and_deletes_nothing(isolated):
    reader = make_run("a")
    found = gc.plan(isolated, at=later(20))
    (run,) = found["runs"]
    assert run["run_id"] == reader.id and run["project"] == "p" and run["state"] == "finished"
    assert [item["file"] for item in run["checkpoints"]] == [name_of(1), name_of(3), name_of(4)]
    assert sorted((item["file"], item["why"]) for item in run["kept"]) == [
        (name_of(2), "best"),
        (name_of(5), "newest"),
    ]
    sizes = sum(item["size"] for item in run["checkpoints"])
    assert sizes > 0 and found["totals"]["bytes"] == sizes
    assert found["totals"]["checkpoints"] == 3 and found["totals"]["runs_examined"] == 1
    assert found["totals"]["projects"] == {"p": {"runs": 1, "checkpoints": 3, "bytes": sizes}}
    assert files(reader) == [name_of(step) for step in LOSSES], "a plan only reads"
    saved = [r for r in read_jsonl(reader.paths.checkpoint_manifest) if "file" in r]
    assert len(saved) == len(LOSSES)


def test_a_plan_never_contains_a_full_path(isolated):
    make_run("a")
    (trash_dir(isolated) / "old-run").mkdir(parents=True)
    text = json.dumps(gc.plan(isolated, at=later(400)))
    assert str(isolated) not in text and isolated.name not in text
    assert str(isolated).replace("\\", "\\\\") not in text


def test_runs_that_ended_recently_or_have_not_ended_are_left_alone(isolated):
    recent = make_run("recent")
    running = make_run("running", finish=False)
    found = gc.plan(isolated)  # judged from now: nothing is 14 days old
    assert found["totals"]["checkpoints"] == 0
    assert found["recent_runs"] == 1 and found["active_runs"] == 1
    assert [run["run_id"] for run in found["runs"]] == [recent.id]

    found = gc.plan(isolated, at=later(20))
    assert [run["run_id"] for run in found["runs"]] == [recent.id], "a running run is never listed"
    gc.apply(found, isolated, at=later(400))
    assert files(running) == [name_of(step) for step in LOSSES]
    assert files(recent) == [name_of(2), name_of(5)]


def test_the_policy_decides_how_much_is_kept(isolated):
    reader = make_run("a")

    def removed(**policy):
        (run,) = gc.plan(isolated, gc.Policy(**policy), at=later(20))["runs"]
        return [item["step"] for item in run["checkpoints"]]

    assert removed(keep_last=3) == [1]  # steps 3, 4, 5 are newest and step 2 is best
    assert removed(keep_last=3, keep_best=False) == [1, 2]
    assert removed(keep_last=0) == [1, 3, 4, 5]
    assert removed(keep_last=0, keep_best=False) == [1, 2, 3, 4, 5]
    assert removed(keep_last=99) == []
    assert removed(older_than_days=30) == []
    assert removed(older_than_days=0, keep_last=1) == [1, 3, 4]
    assert files(reader) == [name_of(step) for step in LOSSES]


def test_the_best_checkpoint_follows_the_metric_the_run_recorded(isolated):
    reader = make_run("a", metric="val/acc")
    kept = lambda: {  # noqa: E731
        item["file"]: item["why"] for item in gc.plan(isolated, at=later(20))["runs"][0]["kept"]
    }
    assert kept() == {name_of(5): "newest"}, "no val/loss, and no metric recorded"

    provenance = read_json(reader.paths.provenance_json)
    provenance["settings"] = {"checkpoints": {"best_metric": "val/acc", "mode": "max"}}
    atomic_write_json(reader.paths.provenance_json, provenance)
    assert kept() == {name_of(5): "newest", name_of(1): "best"}

    provenance["settings"]["checkpoints"]["mode"] = "min"
    atomic_write_json(reader.paths.provenance_json, provenance)
    assert kept() == {name_of(5): "newest", name_of(2): "best"}


def test_the_best_checkpoint_is_the_one_the_script_called_best(isolated):
    """A script, or the Trainer, can choose its metric after the settings were recorded."""
    run = tt.init(project="p", name="acc", config={}, argv=[])
    run.checkpoints.configure(keep_last=0, best_metric="val/acc", mode="max")
    for step, accuracy in {1: 0.2, 2: 0.9, 3: 0.5, 4: 0.6}.items():
        run.checkpoints.save(
            {"step": step},
            step=step,
            metrics={"val/acc": accuracy, "val/loss": step},
            suffix=SUFFIX,
        )
    run.finish()
    reader = RunReader(run.dir)
    policies = [r["policy"] for r in read_jsonl(reader.paths.checkpoint_manifest) if "policy" in r]
    assert policies == [
        {
            "keep_last": 0,
            "best_metric": "val/acc",
            "mode": "max",
            "keep_every": 0,
            "keep_improved": False,
        }
    ]

    (planned,) = gc.plan(isolated, at=later(20))["runs"]
    kept = {item["file"]: item["why"] for item in planned["kept"]}
    # Without the note in the manifest, the lowest val/loss (step 1) would have been "best".
    assert kept == {name_of(4): "newest", name_of(2): "best"}
    assert [item["step"] for item in planned["checkpoints"]] == [1, 3]
    assert [entry["step"] for entry in reader.checkpoints()] == [1, 2, 3, 4]
    assert CheckpointManager(reader.paths.checkpoints_dir).latest().name == name_of(4)


def test_a_checkpoint_another_run_started_from_is_kept(isolated):
    source = make_run("source")
    child = tt.init(project="other", name="child", config={}, argv=[])
    child.use_checkpoint(source.paths.checkpoints_dir / name_of(3))
    child.finish()

    (run,) = [r for r in gc.plan(isolated, at=later(20))["runs"] if r["run_id"] == source.id]
    assert [item["step"] for item in run["checkpoints"]] == [1, 4]
    assert {"file": name_of(3), "why": "another run started from it"} in run["kept"]
    # The declaration protects the file even when only the other project is cleaned.
    (run,) = gc.plan(isolated, gc.Policy(project="p", keep_last=0, keep_best=False), at=later(20))[
        "runs"
    ]
    assert [item["step"] for item in run["checkpoints"]] == [1, 2, 4, 5]


def test_a_checkpoint_without_a_recorded_hash_is_kept(isolated):
    reader = make_run("a")
    records = read_jsonl(reader.paths.checkpoint_manifest)
    for record in records:
        if record.get("step") == 1:
            del record["sha256"]
    reader.paths.checkpoint_manifest.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    (run,) = gc.plan(isolated, at=later(20))["runs"]
    assert {"file": name_of(1), "why": "no recorded hash"} in run["kept"]
    assert [item["step"] for item in run["checkpoints"]] == [3, 4]


def test_one_project_can_be_cleaned_on_its_own(isolated):
    mine = make_run("mine", project="mine")
    theirs = make_run("theirs", project="theirs")
    (trash_dir(isolated) / "old-run").mkdir(parents=True)
    found = gc.plan(isolated, gc.Policy(project="mine"), at=later(400))
    assert [run["run_id"] for run in found["runs"]] == [mine.id]
    assert found["trash"] == [], "the trash belongs to no project"
    gc.apply(found, isolated, at=later(400))
    assert files(mine) == [name_of(2), name_of(5)]
    assert files(theirs) == [name_of(step) for step in LOSSES]
    assert (trash_dir(isolated) / "old-run").is_dir()


# --- applying ---------------------------------------------------------------------------


def test_apply_removes_the_files_and_records_it(isolated):
    reader = make_run("a")
    found = gc.plan(isolated, at=later(20))
    expected = found["totals"]["bytes"]
    done = gc.apply(found, isolated, at=later(400))
    assert done["checkpoints"] == 3 and done["bytes"] == expected and done["skipped"] == []
    assert done["projects"] == {"p": {"runs": 1, "checkpoints": 3, "bytes": expected}}
    assert files(reader) == [name_of(2), name_of(5)]

    # The run's own records agree with the disk afterwards.
    assert [entry["step"] for entry in reader.checkpoints()] == [2, 5]
    deleted = [r["deleted"] for r in read_jsonl(reader.paths.checkpoint_manifest) if "deleted" in r]
    assert deleted == [name_of(1), name_of(3), name_of(4)]
    (event,) = [e for e in reader.events() if e["type"] == "gc"]
    assert event["files"] == deleted and event["bytes"] == expected
    manager = CheckpointManager(reader.paths.checkpoints_dir)
    assert [entry["step"] for entry in manager.entries()] == [2, 5]
    assert manager.latest().name == name_of(5)

    again = gc.plan(isolated, at=later(20))
    assert again["totals"]["checkpoints"] == 0 and again["totals"]["bytes"] == 0
    assert gc.apply(again, isolated, at=later(400))["checkpoints"] == 0
    assert len([e for e in reader.events() if e["type"] == "gc"]) == 1


def test_a_run_that_became_active_again_is_skipped(isolated):
    reader = make_run("a")
    found = gc.plan(isolated, at=later(20))
    status = reader.status()
    atomic_write_json(reader.paths.status_json, {**status, "state": "running", "pid": os.getpid()})
    done = gc.apply(found, isolated, at=later(400))
    assert done["checkpoints"] == 0
    assert done["skipped"] == [{"run_id": reader.id, "why": "the run is active again"}]
    assert files(reader) == [name_of(step) for step in LOSSES]


def test_a_plan_cannot_reach_outside_the_store(isolated, tmp_path):
    reader = make_run("a")
    outside = tmp_path / "precious.pkl"
    outside.write_bytes(b"keep me")
    inside = reader.paths.root / "config.json"
    forged = {
        "runs": [
            {
                "run_id": reader.id,
                "project": "p",
                "checkpoints": [
                    {"file": "../config.json"},
                    {"file": str(outside)},
                    {"file": "../../../../precious.pkl"},
                    {"file": None},
                    {"file": "no-such-file.pkl"},
                ],
                "temporary": [
                    {"file": "config.json"},
                    {"file": "../../../precious.pkl"},
                    {"file": str(outside)},
                ],
            },
            {"run_id": "../../precious", "checkpoints": [{"file": "x"}], "temporary": []},
            {"run_id": str(tmp_path), "checkpoints": [], "temporary": []},
            {"run_id": None},
        ],
        "trash": [
            {"name": ".."},
            {"name": "../runs"},
            {"name": str(tmp_path)},
            {"name": f"../runs/{reader.id}"},
            {"name": None},
            {"name": "missing"},
        ],
    }
    trash_dir(isolated).mkdir(parents=True, exist_ok=True)
    done = gc.apply(forged, isolated, at=later(400))
    assert done["checkpoints"] == 0 and done["temporary_files"] == 0 and done["trash"] == 0
    assert done["bytes"] == 0
    assert outside.read_bytes() == b"keep me" and inside.is_file()
    assert files(reader) == [name_of(step) for step in LOSSES]
    assert runs_dir(isolated).is_dir() and reader.paths.root.is_dir()


# --- temporary files and the trash ------------------------------------------------------


def test_old_temporary_files_are_removed_and_fresh_ones_kept(isolated):
    reader = make_run("a", losses={1: 0.5})
    running = make_run("running", losses={1: 0.5}, finish=False)
    old = reader.paths.checkpoints_dir / ".step-000000009.pkl.1234.tmp"
    nested = reader.paths.artifacts_dir / "deep" / "left.tmp"
    fresh = reader.paths.root / ".status.json.99.tmp"
    not_temporary = reader.paths.root / "notes.tmp.txt"
    busy = running.paths.root / ".status.json.77.tmp"
    nested.parent.mkdir(parents=True)
    for path in (old, nested, fresh, not_temporary, busy):
        path.write_bytes(b"x" * 10)
    two_days_ago = later(-2)
    for path in (old, nested, not_temporary, busy):
        os.utime(path, (two_days_ago, two_days_ago))

    found = gc.plan(isolated)  # too recent for its checkpoints, but not for its debris
    (run,) = found["runs"]
    assert sorted(item["file"] for item in run["temporary"]) == [
        "artifacts/deep/left.tmp",
        "checkpoints/.step-000000009.pkl.1234.tmp",
    ]
    assert found["totals"]["temporary_files"] == 2 and found["totals"]["bytes"] == 20
    done = gc.apply(found, isolated, at=later(400))
    assert done["temporary_files"] == 2 and done["bytes"] == 20
    assert not old.exists() and not nested.exists()
    assert fresh.exists() and not_temporary.exists() and busy.exists()
    assert files(reader) == [name_of(1)]


def test_the_trash_is_emptied_of_what_has_been_there_long_enough(isolated):
    trash = trash_dir(isolated)
    old, recent = trash / "20200101-000000-aaaa", trash / "20200102-000000-bbbb"
    for directory in (old, recent):
        (directory / "checkpoints").mkdir(parents=True)
        (directory / "checkpoints" / "step.pkl").write_bytes(b"x" * 100)
        (directory / "run.json").write_bytes(b"{}")
    (trash / "loose-file.txt").write_bytes(b"not a run")
    long_ago = later(-45)
    os.utime(old, (long_ago, long_ago))

    found = gc.plan(isolated)
    (item,) = found["trash"]
    assert item["name"] == old.name and item["size"] == 102 and 44 < item["age_days"] < 46
    assert {"trash": "loose-file.txt", "why": "not a plain directory"} in found["skipped"]
    assert gc.plan(isolated, gc.Policy(trash_days=60))["trash"] == []

    done = gc.apply(found, isolated, at=later(400))
    assert done["trash"] == 1 and done["bytes"] == 102
    assert not old.exists() and recent.is_dir() and (trash / "loose-file.txt").is_file()


def _link(target, link):
    """A directory link that needs no special rights: a junction on Windows, a symlink elsewhere."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def test_links_are_removed_or_skipped_but_never_followed(isolated, tmp_path):
    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "data.bin").write_bytes(b"x" * 50)
    (precious / "old.tmp").write_bytes(b"x")
    os.utime(precious / "old.tmp", (later(-3), later(-3)))

    # Inside a trashed run: the link goes, what it points at stays.
    trash = trash_dir(isolated)
    doomed = trash / "20200101-000000-aaaa"
    doomed.mkdir(parents=True)
    _link(precious, doomed / "link")
    # In the trash itself: a link is not a removed run.
    _link(precious, trash / "linked-run")
    for path in (doomed, trash / "linked-run"):
        os.utime(path, (later(-45), later(-45)))
    # Inside a run: debris behind a link is not this run's debris.
    reader = make_run("a", losses={1: 0.5})
    _link(precious, reader.paths.artifacts_dir / "link")
    # A whole run directory that is a link.
    _link(reader.paths.root, runs_dir(isolated) / "20200101-000000-zzzz")

    found = gc.plan(isolated, at=later(20))
    assert [item["name"] for item in found["trash"]] == [doomed.name]
    assert found["trash"][0]["size"] == 0, "nothing behind the link is counted"
    assert {"trash": "linked-run", "why": "not a plain directory"} in found["skipped"]
    assert [run["run_id"] for run in found["runs"]] == [reader.id]
    assert found["runs"][0]["temporary"] == []
    assert {
        "run_id": "20200101-000000-zzzz",
        "why": "the run directory is a link, not a directory",
    } in found["skipped"]

    done = gc.apply(found, isolated, at=later(400))
    assert done["trash"] == 1 and not doomed.exists()
    assert sorted(path.name for path in precious.iterdir()) == ["data.bin", "old.tmp"]
    assert (trash / "linked-run").exists() and reader.paths.root.is_dir()

    forged = {"runs": [{"run_id": "20200101-000000-zzzz", "checkpoints": [{"file": name_of(1)}]}]}
    assert gc.apply(forged, isolated, at=later(400))["checkpoints"] == 0
    assert files(reader) == [name_of(1)]


def test_tree_size_counts_plain_files_only(isolated, tmp_path):
    root = tmp_path / "tree"
    (root / "a" / "b").mkdir(parents=True)
    (root / "one").write_bytes(b"x" * 3)
    (root / "a" / "b" / "two").write_bytes(b"x" * 4)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "big").write_bytes(b"x" * 1000)
    _link(outside, root / "a" / "link")
    assert gc.tree_size(root) == 7
    assert gc.tree_size(tmp_path / "missing") == 0


# --- policy and command line ------------------------------------------------------------


@pytest.mark.parametrize(
    "policy",
    [
        {"older_than_days": -1},
        {"older_than_days": float("nan")},
        {"older_than_days": "7"},
        {"older_than_days": True},
        {"trash_days": -0.5},
        {"trash_days": float("inf")},
        {"keep_last": -1},
        {"keep_last": 1.5},
        {"keep_last": True},
    ],
)
def test_a_policy_that_makes_no_sense_is_refused(policy):
    with pytest.raises(ValueError):
        gc.Policy(**policy)


def _args(*argv):
    parser = argparse.ArgumentParser()
    gc_cli.register(parser.add_subparsers())
    return parser.parse_args(["gc", *argv])


def test_the_command_reports_without_apply_and_deletes_with_it(isolated, capsys):
    reader = make_run("a")
    assert gc_cli.cmd_gc(_args("--older-than", "0")) == 0
    printed = capsys.readouterr().out
    assert "Would remove: 3 checkpoint(s) from 1 run(s)" in printed
    assert "dry run: nothing has been deleted" in printed
    assert "1 checkpoint(s): best of their run" in printed
    assert str(isolated) not in printed
    assert files(reader) == [name_of(step) for step in LOSSES]

    assert gc_cli.cmd_gc(_args("--older-than", "0", "--apply")) == 0
    printed = capsys.readouterr().out
    assert "Removed 3 checkpoint(s)" in printed and "The store was" in printed
    assert files(reader) == [name_of(2), name_of(5)]


def test_the_command_takes_its_defaults_from_the_settings(isolated, capsys, tmp_path):
    reader = make_run("a")
    config = tmp_path / "config" / "config.toml"
    settings.set_value(config, "gc.older_than_days", 0.0)
    settings.set_value(config, "gc.keep_last", 2)
    settings.set_value(config, "gc.keep_best", False)

    assert gc_cli.cmd_gc(_args("--json")) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["applied"] is False and "removed" not in report
    assert report["plan"]["policy"] == {
        "older_than_days": 0.0,
        "keep_last": 2,
        "keep_best": False,
        "trash_days": 30.0,
        "project": None,
    }
    assert [item["step"] for item in report["plan"]["runs"][0]["checkpoints"]] == [1, 2, 3]

    assert gc_cli.cmd_gc(_args("--json", "--apply", "--keep-last", "1", "--project", "p")) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["applied"] is True and report["removed"]["checkpoints"] == 4
    # These checkpoints are a few bytes each, smaller than the record of their removal,
    # so the store's size is only checked for being measured.
    assert report["removed"]["bytes"] > 0
    assert report["store_bytes_before"] > 0 and report["store_bytes_after"] > 0
    assert files(reader) == [name_of(5)]

    with pytest.raises(SystemExit, match="keep_last"):
        gc_cli.cmd_gc(_args("--keep-last", "-3"))


def test_a_second_name_for_a_kept_checkpoint_does_not_remove_it(isolated):
    reader = make_run("a")
    best = name_of(2)
    alias = best.upper()
    records = read_jsonl(reader.paths.checkpoint_manifest)
    # A manifest from elsewhere that names the best checkpoint a second time in other
    # letters. Where the file system ignores case both names are one file.
    records.insert(0, {"file": alias, "step": 0, "sha256": "0" * 64})
    reader.paths.checkpoint_manifest.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    one_file = (reader.paths.checkpoints_dir / alias).exists()
    if not one_file:
        # Where case tells names apart, a hard link is the second name for the file.
        os.link(reader.paths.checkpoints_dir / best, reader.paths.checkpoints_dir / alias)
    found = gc.plan(isolated, at=later(20))
    (run,) = found["runs"]
    assert alias not in [item["file"] for item in run["checkpoints"]]
    assert {"file": alias, "why": f"the same file as {best}"} in run["kept"]
    assert "_identity" not in json.dumps(found)
    # A plan written by an earlier version, or by hand, that lists the second name for
    # removal beside the first as kept: applying it leaves the file where it is.
    older = json.loads(json.dumps(found))
    older["runs"][0]["checkpoints"].append({"file": alias, "size": 1, "step": 0})
    done = gc.apply(older, isolated, at=later(400))
    assert (reader.paths.checkpoints_dir / best).is_file()
    assert (reader.paths.checkpoints_dir / alias).exists()
    assert {"run_id": reader.id, "file": alias, "why": "the same file as a kept one"} in [
        {key: item.get(key) for key in ("run_id", "file", "why")} for item in done["skipped"]
    ]


@pytest.mark.parametrize("suffix", [".pt.", ".pt ", "/x.pt", ".."])
def test_a_checkpoint_is_not_written_under_a_name_readers_refuse(isolated, suffix):
    run = tt.init(project="p", name="named", config={}, argv=[])
    with pytest.raises(ValueError, match="plain file name"):
        run.checkpoints.save({"step": 1}, step=1, suffix=suffix)
    # Refused before anything is made, a new directory included.
    fresh = CheckpointManager(isolated / "elsewhere" / "checkpoints")
    with pytest.raises(ValueError, match="plain file name"):
        fresh.save({"step": 1}, step=1, suffix=suffix)
    assert not fresh.directory.exists()
    run.checkpoints.save({"step": 1}, step=1)
    run.finish()
    assert len(RunReader(run.dir).checkpoints()) == 1


def test_a_recorded_file_whose_name_ends_in_tmp_is_not_debris(isolated):
    run = tt.init(project="p", name="tmp", config={}, argv=[])
    run.checkpoints.configure(keep_last=0)
    run.checkpoints.save({"step": 1}, step=1, suffix=".tmp", metrics={"val/loss": 0.1})
    run.finish()
    reader = RunReader(run.dir)
    kept = reader.paths.checkpoints_dir / "step-000000001.tmp"
    debris = reader.paths.checkpoints_dir / ".step-000000002.pkl.1.tmp"
    debris.write_bytes(b"x")
    two_days_ago = later(-2)
    for path in (kept, debris):
        os.utime(path, (two_days_ago, two_days_ago))
    found = gc.plan(isolated)
    (planned,) = found["runs"]
    assert [item["file"] for item in planned["temporary"]] == [
        "checkpoints/.step-000000002.pkl.1.tmp"
    ]
    # A plan from elsewhere that lists the checkpoint as debris does not remove it either.
    planned["temporary"].append({"file": "checkpoints/step-000000001.tmp", "size": 1})
    done = gc.apply(found, isolated, at=later(400))
    assert kept.is_file() and not debris.exists() and done["temporary_files"] == 1
    assert [item["why"] for item in done["skipped"]] == ["a recorded file"]


def test_applying_a_plan_spares_what_it_keeps_and_what_a_manifest_leads_to(isolated):
    reader = make_run("a", losses={1: 0.5})
    directory = reader.paths.checkpoints_dir
    two_days_ago = later(-2)
    unrecorded = directory / "best.tmp"
    unrecorded.write_bytes(b"x")
    os.utime(unrecorded, (two_days_ago, two_days_ago))
    found = gc.plan(isolated)
    (run,) = found["runs"]
    assert [item["file"] for item in run["temporary"]] == ["checkpoints/best.tmp"]
    # A plan that keeps a file and lists it as debris too: kept wins.
    run["kept"].append({"file": "best.tmp", "why": "best"})
    done = gc.apply(json.loads(json.dumps(found)), isolated, at=later(400))
    assert unrecorded.is_file() and done["temporary_files"] == 0
    # A plan that keeps a name this module does not follow removes nothing of the run.
    run["kept"] = [{"file": "best.tmp.", "why": "best"}]
    run["checkpoints"] = [{"file": name_of(1), "size": 1, "step": 1}]
    done = gc.apply(json.loads(json.dumps(found)), isolated, at=later(400))
    assert unrecorded.is_file() and files(reader) == [name_of(1)]
    assert "the plan keeps a name that is not followed" in [s["why"] for s in done["skipped"]]

    # A manifest that names something not followed: which files are recorded is unknown,
    # so nothing is debris.
    with open(reader.paths.checkpoint_manifest, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"file": "sub./step-1.tmp", "step": 9}) + "\n")
    assert gc.plan(isolated)["runs"][0]["temporary"] == []
    run["kept"], run["checkpoints"] = [], []
    done = gc.apply(json.loads(json.dumps(found)), isolated, at=later(400))
    assert unrecorded.is_file()
    assert "the manifest is not followed" in [s["why"] for s in done["skipped"]]


def test_a_run_named_twice_in_a_plan_is_left_alone(isolated):
    reader = make_run("a", losses={1: 0.5})
    unrecorded = reader.paths.checkpoints_dir / "best.tmp"
    unrecorded.write_bytes(b"x")
    two_days_ago = later(-2)
    os.utime(unrecorded, (two_days_ago, two_days_ago))
    # One entry keeps the file, a second entry for the same run lists it as debris.
    plan = {
        "runs": [
            {"run_id": reader.id, "kept": [{"file": "best.tmp"}]},
            {"run_id": reader.id, "temporary": [{"file": "checkpoints/best.tmp", "size": 1}]},
        ]
    }
    done = gc.apply(plan, isolated, at=later(400))
    assert unrecorded.is_file() and done["temporary_files"] == 0
    assert [s["why"] for s in done["skipped"]] == ["named more than once in the plan"] * 2


def test_the_file_a_recorded_link_leads_to_is_not_debris(isolated):
    reader = make_run("a", losses={1: 0.5})
    directory = reader.paths.checkpoints_dir
    data = directory / "data.tmp"
    data.write_bytes(b"x")
    try:
        os.symlink(data, directory / "best.pt")
    except OSError:
        pytest.skip("this system does not let the test make a symbolic link")
    two_days_ago = later(-2)
    os.utime(data, (two_days_ago, two_days_ago))
    with open(reader.paths.checkpoint_manifest, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"file": "best.pt", "step": 2, "sha256": "0" * 64}) + "\n")
    found = gc.plan(isolated)
    assert found["runs"][0]["temporary"] == []
    found["runs"][0]["temporary"].append({"file": "checkpoints/data.tmp", "size": 1})
    gc.apply(found, isolated, at=later(400))
    assert data.is_file()


def test_only_what_the_planner_would_remove_now_is_removed(isolated, monkeypatch):
    reader = make_run("a")
    found = gc.plan(isolated, at=later(20))
    (run,) = found["runs"]
    kept = [item["file"] for item in run["kept"]]
    going = [item["file"] for item in run["checkpoints"]]
    assert kept and going

    # A plan that does not say how it was made removes nothing.
    bare = {"runs": [{"run_id": reader.id, "checkpoints": [{"file": going[0]}]}]}
    done = gc.apply(bare, isolated, at=later(400))
    assert done["checkpoints"] == 0 and len(files(reader)) == len(LOSSES)

    # A plan that lists what the planner keeps, and forgets to say it is kept.
    forged = json.loads(json.dumps(found))
    forged["runs"][0]["kept"] = []
    forged["runs"][0]["checkpoints"] = [{"file": name, "size": 1} for name in kept]
    done = gc.apply(forged, isolated, at=later(400))
    assert done["checkpoints"] == 0 and len(files(reader)) == len(LOSSES)
    assert {s["why"] for s in done["skipped"]} == {"the planner would not remove it now"}

    # A manifest that is there and cannot be read is not an empty one: nothing is chosen.
    failing_reads(monkeypatch, reader.paths.checkpoint_manifest)
    blind = gc.plan(isolated, at=later(20))
    assert blind["runs"] == []
    assert "a manifest is not followed" in [s["why"] for s in blind["skipped"]]
    done = gc.apply(json.loads(json.dumps(found)), isolated, at=later(400))
    assert done["checkpoints"] == 0 and len(files(reader)) == len(LOSSES)
    monkeypatch.undo()

    # The plan as the planner made it is carried out.
    done = gc.apply(found, isolated, at=later(400))
    assert done["checkpoints"] == len(going) and sorted(files(reader)) == sorted(kept)


def test_the_manifest_is_never_a_checkpoint_to_remove(isolated):
    reader = make_run("a")
    records = read_jsonl(reader.paths.checkpoint_manifest)
    records.insert(0, {"file": "manifest.jsonl", "step": 0, "sha256": "0" * 64})
    reader.paths.checkpoint_manifest.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    found = gc.plan(isolated, at=later(20))
    assert "manifest.jsonl" not in [item["file"] for item in found["runs"][0]["checkpoints"]]
    assert {"run_id": reader.id, "file": "manifest.jsonl", "why": "the manifest itself"} in found[
        "skipped"
    ]
    gc.apply(found, isolated, at=later(400))
    assert reader.paths.checkpoint_manifest.is_file()


def test_a_recorded_link_protects_what_it_leads_to(isolated):
    reader = make_run("a")
    directory = reader.paths.checkpoints_dir
    target = directory / name_of(1)  # neither newest nor best: removable on its own
    try:
        os.symlink(target, directory / "best.pt")
    except OSError:
        pytest.skip("this system does not let the test make a symbolic link")
    with open(reader.paths.checkpoint_manifest, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"file": "best.pt", "step": 9, "sha256": "0" * 64}) + "\n")
    found = gc.plan(isolated, at=later(20))
    (run,) = found["runs"]
    assert {"file": name_of(1), "why": "a recorded link leads to it"} in run["kept"]
    gc.apply(found, isolated, at=later(400))
    assert target.is_file()


def test_a_linked_trash_is_left_alone(isolated, tmp_path):
    make_run("a")
    outside = tmp_path / "outside"
    (outside / "precious").mkdir(parents=True)
    # Old enough that only the link stands between it and removal.
    os.utime(outside / "precious", (later(-100), later(-100)))
    _link(outside, trash_dir(isolated))
    found = gc.plan(isolated, at=later(20))
    assert found["trash"] == []
    found["trash"] = [{"name": "precious", "size": 1, "age_days": 99}]
    done = gc.apply(found, isolated, at=later(400))
    assert (outside / "precious").is_dir() and done["trash"] == 0
    assert {"trash": "precious", "why": "not a plain directory in the trash"} in done["skipped"]


def failing_reads(monkeypatch, *paths):
    """Make these files open as usual and then fail when read, as a failing disk does."""
    import builtins

    real = builtins.open
    names = {os.path.normcase(os.path.abspath(path)) for path in paths}

    class Broken:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def seek(self, *args):
            return 0

        def read(self, *args):
            raise OSError(5, "Input/output error")

        def __iter__(self):
            raise OSError(5, "Input/output error")

    def opened(file, *args, **kwargs):
        handle = real(file, *args, **kwargs)
        try:
            broken = os.path.normcase(os.path.abspath(file)) in names
        except TypeError:
            broken = False
        return Broken(handle) if broken else handle

    monkeypatch.setattr(builtins, "open", opened)


def test_a_manifest_that_opens_and_cannot_be_read_is_not_an_empty_one(isolated, monkeypatch):
    reader = make_run("a")
    reader.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    result = reader.paths.artifacts_dir / "results.tmp"
    result.write_bytes(b"kept")
    os.utime(result, (later(-2), later(-2)))
    reader.paths.artifact_manifest.write_text(
        json.dumps({"file": "results.tmp"}) + "\n", encoding="utf-8"
    )
    honest = gc.plan(isolated, at=later(20))
    assert honest["runs"][0]["temporary"] == [] and honest["runs"][0]["checkpoints"]

    failing_reads(monkeypatch, reader.paths.artifact_manifest)
    blind = gc.plan(isolated, at=later(20))
    assert blind["runs"] == []
    assert {"run_id": reader.id, "why": "a manifest is not followed"} in blind["skipped"]
    # A plan that lists the recorded file as debris removes nothing while the record of
    # it cannot be read.
    forged = json.loads(json.dumps(honest))
    forged["runs"][0]["temporary"] = [{"file": "artifacts/results.tmp", "size": 4}]
    done = gc.apply(forged, isolated, at=later(400))
    assert result.is_file() and done["temporary_files"] == 0 and done["checkpoints"] == 0
    assert len(files(reader)) == len(LOSSES)


def test_a_whole_manifest_line_that_is_not_json_leaves_the_run_alone(isolated):
    reader = make_run("a")
    with open(reader.paths.checkpoint_manifest, "a", encoding="utf-8") as handle:
        handle.write('{"file": "step-0000\n')
    found = gc.plan(isolated, at=later(20))
    assert found["runs"] == []
    assert {"run_id": reader.id, "why": "a manifest is not followed"} in found["skipped"]


def test_what_a_crash_leaves_at_the_end_of_a_manifest_does_not_stop_a_cleanup(isolated):
    reader = make_run("a")
    with open(reader.paths.checkpoint_manifest, "a", encoding="utf-8") as handle:
        handle.write('{"file": "step-0000')
    found = gc.plan(isolated, at=later(20))
    assert found["runs"][0]["checkpoints"] and found["skipped"] == []
    # Recording the removal does not close the piece into a line no cleanup reads past.
    done = gc.apply(found, isolated, at=later(400))
    assert done["checkpoints"] == len(found["runs"][0]["checkpoints"])
    assert b'"step-0000\n' not in reader.paths.checkpoint_manifest.read_bytes()
    debris = reader.paths.checkpoints_dir / ".step-000000009.pkl.1.tmp"
    debris.write_bytes(b"x")
    os.utime(debris, (later(-2), later(-2)))
    again = gc.plan(isolated, at=later(20))
    assert again["skipped"] == [] and len(again["runs"][0]["temporary"]) == 1


def test_nothing_is_removed_through_a_linked_runs_directory(isolated, tmp_path):
    from training_tracker.paths import runs_dir

    reader = make_run("a")
    honest = gc.plan(isolated, at=later(20))
    assert honest["runs"][0]["checkpoints"]
    elsewhere = tmp_path / "elsewhere"
    os.rename(runs_dir(isolated), elsewhere)
    _link(elsewhere, runs_dir(isolated))
    assert len(files(reader)) == len(LOSSES)  # still reached through the link
    found = gc.plan(isolated, at=later(20))
    assert found["runs"] == []
    assert {"why": "the runs directory is a link, not a directory"} in found["skipped"]
    done = gc.apply(honest, isolated, at=later(400))
    assert done["checkpoints"] == 0 and len(files(reader)) == len(LOSSES)


@pytest.mark.parametrize("record", ["provenance_json", "status_json", "run_json"])
@pytest.mark.parametrize("damage", ["read fails", "cut short", "a directory"])
def test_a_record_that_cannot_be_read_leaves_the_run_alone(isolated, monkeypatch, record, damage):
    reader = make_run("a")
    path = getattr(reader.paths, record)
    assert path.is_file()
    honest = gc.plan(isolated, at=later(20))
    assert honest["runs"][0]["checkpoints"]
    if damage == "read fails":
        failing_reads(monkeypatch, path)
    elif damage == "cut short":
        path.write_bytes(path.read_bytes()[:10])
    else:
        path.unlink()
        path.mkdir()
    # Without its status a run looks abandoned, and without `run.json` it looks like a
    # run of no project: neither is a reason to delete from it.
    for policy in (gc.Policy(), gc.Policy(project="unsorted"), gc.Policy(older_than_days=0)):
        found = gc.plan(isolated, policy, at=later(20))
        assert found["runs"] == [] and found["active_runs"] == 0
        # A directory with neither record file is not listed as a run in the first place.
        if (record, damage) != ("run_json", "a directory"):
            why = f"its {path.name} cannot be read"
            assert {"run_id": reader.id, "why": why} in found["skipped"]
    done = gc.apply(honest, isolated, at=later(400))
    assert done["checkpoints"] == 0 and len(files(reader)) == len(LOSSES)


def test_a_manifest_that_is_a_link_leaves_the_run_alone(isolated, tmp_path):
    reader = make_run("a")
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    reader.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(empty, reader.paths.artifact_manifest)
    except OSError:
        pytest.skip("this system does not let the test make a symbolic link")
    found = gc.plan(isolated, at=later(20))
    assert found["runs"] == []
    assert {"run_id": reader.id, "why": "a manifest is not followed"} in found["skipped"]


def test_a_last_manifest_record_with_no_line_break_counts(isolated):
    reader = make_run("a")
    # The best checkpoint by a record the ordinary reader passes over: it has no line break.
    last = dict(reader.checkpoints()[0], metrics={"val/loss": 0.0})
    with open(reader.paths.checkpoint_manifest, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(last))
    (run,) = gc.plan(isolated, at=later(20))["runs"]
    assert {"file": name_of(1), "why": "best"} in run["kept"]


def test_what_a_damaged_run_started_from_is_still_kept(isolated):
    first = make_run("a")
    second = make_run("b")
    entry = first.checkpoints()[2]  # neither newest nor best
    going = gc.plan(isolated, at=later(20))["runs"][0]["checkpoints"]
    assert entry["file"] in [item["file"] for item in going]
    second.paths.lineage.write_text(
        json.dumps({"sha256": entry["sha256"], "path": "start.pkl"}) + "\n", encoding="utf-8"
    )
    # No longer listed as a run at all, and its declaration still stands.
    second.paths.run_json.unlink()
    second.paths.run_json.mkdir()
    found = gc.plan(isolated, at=later(20))
    (run,) = found["runs"]
    assert run["run_id"] == first.id
    assert {"file": entry["file"], "why": "another run started from it"} in run["kept"]


@pytest.mark.parametrize("tail", ["\n", ""])
def test_a_lineage_line_that_does_not_read_stops_every_checkpoint_removal(isolated, tail):
    make_run("a")
    second = make_run("b")
    second.paths.lineage.write_text('{"sha256": "0000' + tail, encoding="utf-8")
    found = gc.plan(isolated, at=later(20))
    assert [run["checkpoints"] for run in found["runs"]] == [[], []]
    assert second.id in [item.get("run_id") for item in found["skipped"]]


@pytest.mark.parametrize("age", [None, -1, float("nan"), "99"])
def test_a_trash_entry_whose_wait_the_plan_does_not_give_stays(isolated, age):
    make_run("a")
    waiting = trash_dir(isolated) / "waiting"
    waiting.mkdir(parents=True)
    os.utime(waiting, (later(-100), later(-100)))
    found = gc.plan(isolated, at=later(20))
    assert [item["name"] for item in found["trash"]] == ["waiting"]
    forged = json.loads(json.dumps(found))
    forged["trash"][0]["age_days"] = age
    done = gc.apply(forged, isolated, at=later(400))
    assert waiting.is_dir() and done["trash"] == 0
    assert {"trash": "waiting", "why": "the plan does not say how long it had waited"} in done[
        "skipped"
    ]
    done = gc.apply(found, isolated, at=later(400))
    assert not waiting.exists() and done["trash"] == 1


def test_a_number_too_large_in_a_manifest_or_as_the_time_does_not_stop_a_cleanup(isolated):
    reader = make_run("a")
    with pytest.raises(ValueError, match="at must be a time"):
        gc.plan(isolated, at=10**400)
    run = tt.init(project="p", name="kept", config={}, argv=[])
    run.checkpoints.configure(keep_last=0, keep_improved=True)
    run.checkpoints.save({"step": 1}, step=1, metrics={"val/loss": 0.5})
    run.finish()
    for one in (reader, RunReader(run.dir)):
        last = dict(one.checkpoints()[0], metrics={"val/loss": 10**400})
        with open(one.paths.checkpoint_manifest, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(last) + "\n")
    found = gc.plan(isolated, at=later(20))
    assert len(found["runs"]) == 2


def test_a_lineage_that_cannot_be_read_stops_every_checkpoint_removal(isolated, monkeypatch):
    first = make_run("a")
    second = make_run("b")
    second.paths.lineage.write_text(
        json.dumps({"sha256": "0" * 64, "path": "start.pkl"}) + "\n", encoding="utf-8"
    )
    honest = gc.plan(isolated, at=later(20))
    assert all(run["checkpoints"] for run in honest["runs"])

    failing_reads(monkeypatch, second.paths.lineage)
    found = gc.plan(isolated, at=later(20))
    assert [run["checkpoints"] for run in found["runs"]] == [[], []]
    assert {item["why"] for run in found["runs"] for item in run["kept"]} >= {
        "what other runs started from cannot be told"
    }
    assert {
        "run_id": second.id,
        "why": "its lineage cannot be read, so no checkpoint of any run is removed",
    } in found["skipped"]
    # The plan made while it could be read is not carried out while it cannot.
    done = gc.apply(json.loads(json.dumps(honest)), isolated, at=later(400))
    assert done["checkpoints"] == 0
    assert len(files(first)) == len(LOSSES) and len(files(second)) == len(LOSSES)
    monkeypatch.undo()
    done = gc.apply(honest, isolated, at=later(400))
    assert done["checkpoints"] == sum(len(run["checkpoints"]) for run in honest["runs"])


def test_a_plan_from_the_future_does_not_make_a_file_older_than_it_is(isolated):
    reader = make_run("a")
    fresh = reader.paths.checkpoints_dir / ".step-000000009.pkl.1.tmp"
    fresh.write_bytes(b"x")
    found = gc.plan(isolated, at=later(2))
    assert [item["file"] for item in found["runs"][0]["temporary"]] == [
        "checkpoints/.step-000000009.pkl.1.tmp"
    ]
    # Applied now, by this machine's clock, the file is seconds old and stays.
    done = gc.apply(json.loads(json.dumps(found)), isolated)
    assert fresh.is_file() and done["temporary_files"] == 0
    assert "the planner would not remove it now" in [item["why"] for item in done["skipped"]]
    # Two days on, it goes.
    done = gc.apply(found, isolated, at=later(2))
    assert not fresh.exists() and done["temporary_files"] == 1


def test_numbers_too_large_to_be_times_are_refused_not_raised(isolated):
    huge = 10**400
    with pytest.raises(ValueError, match="older_than_days"):
        gc.Policy(older_than_days=huge)
    with pytest.raises(ValueError, match="trash_days"):
        gc.Policy(trash_days=huge)
    reader = make_run("a")
    waiting = trash_dir(isolated) / "waiting"
    waiting.mkdir(parents=True)
    found = gc.plan(isolated, at=later(20))
    for change in (
        {"at": huge},
        {"policy": {"older_than_days": huge}},
        {"policy": {"trash_days": huge}},
        {},
    ):
        plan = {**json.loads(json.dumps(found)), **change}
        plan["trash"] = [{"name": "waiting", "size": 1, "age_days": huge}]
        done = gc.apply(plan, isolated, at=later(400))
        assert waiting.is_dir() and done["trash"] == 0
        if change:
            assert done["checkpoints"] == 0 and len(files(reader)) == len(LOSSES)


def test_a_last_record_the_planner_counted_is_not_cut_off(isolated):
    reader = make_run("a")
    last = dict(reader.checkpoints()[0], note="counted")
    with open(reader.paths.checkpoint_manifest, "ab") as handle:
        handle.write(json.dumps(last).encode("utf-8") + b"\x0b")
    found = gc.plan(isolated, at=later(20))
    assert found["skipped"] == [] and found["runs"][0]["checkpoints"]
    done = gc.apply(found, isolated, at=later(400))
    assert done["checkpoints"] >= 1
    assert b'"note": "counted"' in reader.paths.checkpoint_manifest.read_bytes()
    assert gc.plan(isolated, at=later(20))["skipped"] == []


def test_what_a_run_in_the_trash_started_from_is_kept(isolated):
    first = make_run("a")
    second = make_run("b")
    entry = first.checkpoints()[2]  # neither newest nor best
    second.paths.lineage.write_text(
        json.dumps({"sha256": entry["sha256"], "path": "start.pkl"}) + "\n", encoding="utf-8"
    )
    trash_dir(isolated).mkdir(parents=True, exist_ok=True)
    os.rename(second.paths.root, trash_dir(isolated) / second.id)
    (run,) = gc.plan(isolated, at=later(20))["runs"]
    assert {"file": entry["file"], "why": "another run started from it"} in run["kept"]
    # And one in the trash whose declarations cannot be read stops every removal.
    (trash_dir(isolated) / second.id / "lineage.jsonl").write_text("{", encoding="utf-8")
    found = gc.plan(isolated, at=later(20))
    assert found["runs"][0]["checkpoints"] == []
    assert f"trash/{second.id}" in [item.get("run_id") for item in found["skipped"]]


def test_the_store_is_locked_from_the_asking_again_to_the_last_removal(isolated, monkeypatch):
    import contextlib

    from training_tracker.store import trash as trash_store

    reader = make_run("a")
    waiting = trash_dir(isolated) / "waiting"
    waiting.mkdir(parents=True)
    os.utime(waiting, (later(-100), later(-100)))
    found = gc.plan(isolated, at=later(20))
    held = []
    seen = []

    @contextlib.contextmanager
    def lock(home=None, timeout=None):
        assert not held, "the lock is not taken twice"
        assert Path(home) == Path(isolated)
        held.append(True)
        try:
            yield
        finally:
            held.clear()

    def watched(name):
        real = getattr(gc, name)

        def call(*args, **kwargs):
            seen.append((name, bool(held)))
            return real(*args, **kwargs)

        monkeypatch.setattr(gc, name, call)

    monkeypatch.setattr(gc, "store_lock", lock)
    for name in ("_recorded", "_remove_tree", "record_purged", "_drop_torn_tail"):
        watched(name)
    real_frozen = gc._frozen
    frozen_under_lock = []

    def frozen(listed):
        frozen_under_lock.append(bool(held))
        return real_frozen(listed)

    monkeypatch.setattr(gc, "_frozen", frozen)
    done = gc.apply(found, isolated, at=later(400))
    assert done["trash"] == 1 and done["checkpoints"] >= 1
    assert {name for name, _ in seen} == {
        "_recorded",
        "_remove_tree",
        "record_purged",
        "_drop_torn_tail",
    }
    # Everything that removes or records a removal runs with the lock held, and so does
    # the last reading of the run (the first asking, before it, reads without).
    assert all(locked for name, locked in seen if name != "_recorded"), seen
    assert seen[-1][1] and frozen_under_lock[-1] is True
    # The first asking reads without the lock: it is not held over the whole of it.
    assert frozen_under_lock[0] is False

    # A lock that cannot be had: nothing is removed, and it says so.
    other = make_run("c")

    def busy(home=None, timeout=None):
        raise trash_store.StoreBusy("busy")

    monkeypatch.setattr(gc, "store_lock", busy)
    done = gc.apply(gc.plan(isolated, at=later(20)), isolated, at=later(400))
    assert done["checkpoints"] == 0 and len(files(other)) == len(LOSSES)
    assert {item["why"] for item in done["skipped"]} == {
        "another tt command holds the store; try again shortly"
    }
    assert reader.paths.root.is_dir()


def test_what_is_declared_or_changed_after_the_first_asking_still_counts(isolated, monkeypatch):
    first = make_run("a")
    second = make_run("b")
    found = gc.plan(isolated, at=later(20))
    going = {run["run_id"]: [c["file"] for c in run["checkpoints"]] for run in found["runs"]}
    wanted = first.checkpoints()[2]
    assert wanted["file"] in going[first.id] and name_of(1) in going[second.id]
    real = gc._planned_again

    def then_things_change(*args):
        fresh = real(*args)
        # After the planner has been asked again and before anything is removed: another
        # run declares one checkpoint as its input, and a new record makes another the best.
        second.paths.lineage.write_text(
            json.dumps({"sha256": wanted["sha256"], "path": "start.pkl"}) + "\n", encoding="utf-8"
        )
        best = dict(second.checkpoints()[0], metrics={"val/loss": 0.0})
        with open(second.paths.checkpoint_manifest, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(best) + "\n")
        return fresh

    monkeypatch.setattr(gc, "_planned_again", then_things_change)
    done = gc.apply(found, isolated, at=later(400))
    assert wanted["file"] in files(first) and name_of(1) in files(second)
    assert done["checkpoints"] == len(going[first.id]) + len(going[second.id]) - 2


def test_a_run_whose_supervisor_is_alive_is_not_cleaned(isolated):
    reader = make_run("a")
    found = gc.plan(isolated, at=later(20))
    assert found["runs"][0]["checkpoints"]
    status = json.loads(reader.paths.status_json.read_text(encoding="utf-8"))
    assert status["state"] == "finished"
    # Finished, by its own account, and the process that supervises it has more to write.
    status.update(supervisor_pid=os.getpid(), pid=None)
    status.pop("host", None)
    reader.paths.status_json.write_text(json.dumps(status), encoding="utf-8")
    again = gc.plan(isolated, at=later(20))
    assert again["runs"] == [] and again["active_runs"] == 1
    done = gc.apply(found, isolated, at=later(400))
    assert done["checkpoints"] == 0 and len(files(reader)) == len(LOSSES)
    assert {"run_id": reader.id, "why": "the run is active again"} in done["skipped"]


def _watch_the_lock(monkeypatch, look):
    """Replace the store's lock by one that notes what `look()` sees as it is taken and let go."""
    import contextlib

    from training_tracker.store import trash as trash_store

    class Seen(list):
        homes: set

    seen = Seen()

    @contextlib.contextmanager
    def lock(home=None, timeout=None):
        before = look()
        yield
        seen.append((before, look()))
        homes.add(Path(home))

    homes = set()
    seen.homes = homes
    monkeypatch.setattr(trash_store, "store_lock", lock)
    return seen


def test_a_run_declares_what_it_starts_from_under_the_store_lock(isolated, monkeypatch):
    source = make_run("a")
    run = tt.init(project="p", name="child", config={}, argv=[])
    lineage = RunReader(run.dir).paths.lineage
    seen = _watch_the_lock(monkeypatch, lambda: lineage.is_file() and lineage.stat().st_size)
    run.use_checkpoint(source.paths.checkpoints_dir / name_of(3))
    run.finish()
    # Not there when the lock was taken, written when it was let go.
    assert (False, True) in [(bool(before), bool(after)) for before, after in seen]
    assert seen.homes == {Path(isolated)}


def test_a_run_becomes_running_under_the_store_lock(isolated, monkeypatch):
    from training_tracker.paths import runs_dir

    def states():
        found = []
        for path in sorted(runs_dir(isolated).glob("*/status.json")):
            found.append(json.loads(path.read_text(encoding="utf-8")).get("state"))
        return found

    seen = _watch_the_lock(monkeypatch, states)
    run = tt.init(project="p", name="starting", config={}, argv=[])
    # It is `created`, with its process named, from before it can be found.
    assert (["created"], ["running"]) in seen and seen.homes == {Path(isolated)}
    run.finish()


def test_a_run_replaced_by_one_of_another_project_is_not_cleaned(isolated, monkeypatch):
    reader = make_run("a", project="p")
    found = gc.plan(isolated, gc.Policy(project="p"), at=later(20))
    assert found["runs"][0]["checkpoints"]
    real = gc._planned_again

    def then_it_is_replaced(*args):
        fresh = real(*args)
        meta = json.loads(reader.paths.run_json.read_text(encoding="utf-8"))
        reader.paths.run_json.write_text(json.dumps({**meta, "project": "q"}), encoding="utf-8")
        return fresh

    monkeypatch.setattr(gc, "_planned_again", then_it_is_replaced)
    done = gc.apply(found, isolated, at=later(400))
    assert done["checkpoints"] == 0 and len(files(reader)) == len(LOSSES)
    assert {"run_id": reader.id, "why": "the run is in another project now"} in done["skipped"]


def test_a_lineage_rewritten_between_two_runs_is_read_again(isolated, monkeypatch):
    first = make_run("a")
    second = make_run("c")
    child = make_run("b")
    found = gc.plan(isolated, at=later(20))
    order = [run["run_id"] for run in found["runs"]]
    last = {r.id: r for r in (first, second, child)}[order[-1]]
    wanted = next(
        c for c in last.checkpoints() if c["file"] == found["runs"][-1]["checkpoints"][0]["file"]
    )

    def line(digest):
        return json.dumps({"sha256": digest, "path": "start.pkl"}) + "\n"

    child.paths.lineage.write_text(line("0" * 64), encoding="utf-8")
    was = child.paths.lineage.stat()
    real = gc._drop_torn_tail
    calls = []

    def then_the_child_declares(path):
        real(path)
        if not calls:
            # Same size, and (as on a system with coarse times) the same time.
            child.paths.lineage.write_text(line(wanted["sha256"]), encoding="utf-8")
            os.utime(child.paths.lineage, ns=(was.st_atime_ns, was.st_mtime_ns))
        calls.append(path)

    monkeypatch.setattr(gc, "_drop_torn_tail", then_the_child_declares)
    # The file counts as just written however slowly this test runs.
    monkeypatch.setattr(gc.time, "time_ns", lambda: was.st_mtime_ns + 10**9)
    gc.apply(found, isolated, at=later(400))
    assert len(calls) >= 2 and wanted["file"] in files(last)


def test_no_checkpoint_is_removed_from_a_run_whose_manifest_cannot_be_written(isolated):
    import stat as stat_module

    reader = make_run("a")
    found = gc.plan(isolated, at=later(20))
    assert found["runs"][0]["checkpoints"]
    os.chmod(reader.paths.checkpoint_manifest, stat_module.S_IREAD)
    try:
        if gc._writable(reader.paths.checkpoint_manifest):
            pytest.skip("this account writes to read-only files")
        done = gc.apply(found, isolated, at=later(400))
    finally:
        os.chmod(reader.paths.checkpoint_manifest, stat_module.S_IREAD | stat_module.S_IWRITE)
    assert done["checkpoints"] == 0 and len(files(reader)) == len(LOSSES)
    assert {"run_id": reader.id, "why": "its manifest cannot be written"} in done["skipped"]


def test_a_run_kept_outside_any_store_makes_no_lock_file(isolated, monkeypatch, tmp_path):
    from training_tracker.store import trash as trash_store

    elsewhere = tmp_path / "deep" / "elsewhere" / "run"
    assert trash_store.run_store(elsewhere) is None
    assert trash_store.run_store(Path(isolated) / "runs" / "x") == Path(isolated)
    # A folder named `runs` in someone's project is not a store, and gets no lock file.
    project = tmp_path / "project"
    assert trash_store.run_store(project / "runs" / "exp1") is None
    with trash_store.run_lock_if_free(project / "runs" / "exp1") as held:
        assert held is False
    assert not (project / "journal.lock").exists()
    # Another store than the one in use is known by what it keeps.
    (project / "trash").mkdir(parents=True)
    assert trash_store.run_store(project / "runs" / "exp1") == project
    monkeypatch.setenv("TT_RUN_DIR", str(elsewhere))
    run = tt.init(project="p", name="outside", config={}, argv=[])
    run.finish()
    assert elsewhere.is_dir() and not (tmp_path / "deep" / "journal.lock").exists()


def test_a_resumed_run_lists_its_checkpoints_again_once_it_has_the_lock(isolated, monkeypatch):
    import contextlib

    from training_tracker.store import trash as trash_store

    reader = make_run("a")
    gone = reader.paths.checkpoints_dir / name_of(3)

    @contextlib.contextmanager
    def lock(home=None, timeout=None):
        # What a cleanup that held the lock just before did.
        if gone.exists():
            gone.unlink()
        yield

    monkeypatch.setattr(trash_store, "store_lock", lock)
    monkeypatch.setenv("TT_RESUME_FROM", reader.id)
    run = tt.init(project="p", name="a", config={}, argv=[])
    try:
        listed = [entry["file"] for entry in run.checkpoints._entries]
        assert name_of(3) not in listed and name_of(5) in listed
    finally:
        run.finish()


def test_a_manifest_that_only_looks_writable_stops_the_removal(isolated, monkeypatch):
    import builtins

    reader = make_run("a")
    found = gc.plan(isolated, at=later(20))
    assert found["runs"][0]["checkpoints"]
    manifest = os.path.normcase(os.path.abspath(reader.paths.checkpoint_manifest))
    real = builtins.open

    def opened(file, mode="r", *args, **kwargs):
        # As where a permission bit says yes and the system says no.
        if "+" in mode and isinstance(file, (str, os.PathLike)):
            if os.path.normcase(os.path.abspath(file)) == manifest:
                raise PermissionError(13, "Permission denied")
        return real(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", opened)
    assert os.access(reader.paths.checkpoint_manifest, os.W_OK)
    done = gc.apply(found, isolated, at=later(400))
    assert done["checkpoints"] == 0 and len(files(reader)) == len(LOSSES)
    assert {"run_id": reader.id, "why": "its manifest cannot be written"} in done["skipped"]


def test_a_checkpoint_that_vanishes_while_they_are_listed_is_left_out(isolated, monkeypatch):
    reader = make_run("a")
    monkeypatch.setenv("TT_RESUME_FROM", reader.id)
    run = tt.init(project="p", name="a", config={}, argv=[])
    try:
        gone = reader.paths.checkpoints_dir / name_of(3)
        gone.unlink()
        real = Path.is_file
        # Seen as there, and gone by the time its size is asked for.
        monkeypatch.setattr(Path, "is_file", lambda self: self == gone or real(self))
        run.checkpoints.reload()
        listed = [entry["file"] for entry in run.checkpoints._entries]
        assert name_of(3) not in listed and name_of(5) in listed
    finally:
        monkeypatch.undo()
        run.finish()


def test_a_checkpoint_is_hashed_before_the_lock_is_taken(isolated, monkeypatch):
    import contextlib

    from training_tracker.store import lineage as lineage_store
    from training_tracker.store import trash as trash_store

    source = make_run("a")
    run = tt.init(project="p", name="child", config={}, argv=[])
    held = []
    hashed = []

    @contextlib.contextmanager
    def lock(home=None, timeout=None):
        held.append(True)
        try:
            yield
        finally:
            held.clear()

    real = lineage_store.sha256_file

    def hashing(path, *args, **kwargs):
        hashed.append(bool(held))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(trash_store, "store_lock", lock)
    monkeypatch.setattr(lineage_store, "sha256_file", hashing)
    run.use_checkpoint(source.paths.checkpoints_dir / name_of(3))
    run.finish()
    assert hashed and hashed[0] is False
