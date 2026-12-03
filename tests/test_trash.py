"""The trash: `tt rm`, `tt restore`, the seal on a removed run and the journal of moves."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from training_tracker import init
from training_tracker._util import atomic_write_json, read_jsonl
from training_tracker.launcher.cli import main
from training_tracker.paths import runs_dir, trash_dir
from training_tracker.store import gc, trash
from training_tracker.store.bundle import import_run
from training_tracker.store.reader import RunReader, list_runs

SRC = Path(__file__).resolve().parents[1] / "src"
_DAY = 86400.0


def make_run(name: str = "a", **config) -> RunReader:
    run = init(project="demo", name=name, config=config or {"lr": 0.1}, argv=[])
    for step in range(3):
        run.log({"loss": 1.0 / (step + 1)}, step=step)
    run.finish()
    # These records stand for runs whose writer has exited.
    status = json.loads(run.paths.status_json.read_text(encoding="utf-8"))
    status.update(pid=None, supervisor_pid=None)
    run.paths.status_json.write_text(json.dumps(status), encoding="utf-8")
    return RunReader(run.dir)


def files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def ops(home: Path) -> list[tuple[str, str]]:
    return [(record["op"], record["trash"]) for record in trash.journal(home)]


# --- there and back ------------------------------------------------------------------------


def test_a_restored_run_is_the_files_that_left_and_one_more_event(store, capsys):
    reader = make_run()
    before = files(reader.paths.root)

    assert main(["rm", reader.id]) == 0
    assert list_runs() == [] and (trash_dir() / reader.id).is_dir()
    assert f"tt restore {reader.id}" in capsys.readouterr().out
    assert files(trash_dir() / reader.id) == before, "the trash holds what was removed"

    assert main(["restore", reader.id]) == 0
    assert "its record is as it was" in capsys.readouterr().out
    after = files(reader.paths.root)
    events = after.pop("events.jsonl")
    was = before.pop("events.jsonl")
    assert after == before, "no file of the run was rewritten"
    # The event log only grew: what was there is still there, byte for byte.
    assert events.startswith(was)
    (added,) = events[len(was) :].splitlines()
    event = json.loads(added)
    assert event["type"] == "restored" and event["verified"] is True
    assert event["trash"] == reader.id and event["why"] == "rm"
    assert [r.id for r in list_runs()] == [reader.id]
    assert list(trash_dir().iterdir()) == []


def test_a_second_copy_never_lands_inside_the_first(store):
    """`shutil.move` puts a directory inside one that already has the name."""
    reader = make_run()
    earlier = trash_dir() / reader.id
    earlier.mkdir(parents=True)
    (earlier / "keep.txt").write_text("an earlier copy", encoding="utf-8")

    assert main(["rm", reader.id]) == 0
    assert sorted(p.name for p in trash_dir().iterdir()) == [reader.id, f"{reader.id}.2"]
    assert files(earlier) == {"keep.txt": b"an earlier copy"}
    assert (trash_dir() / f"{reader.id}.2" / "run.json").is_file()


def test_the_journal_only_grows(store):
    reader = make_run()
    assert main(["rm", reader.id]) == 0
    first = trash.journal_path().read_bytes()
    (record,) = trash.journal()
    assert record["op"] == "trashed" and record["why"] == "rm" and record["run"] == reader.id
    assert "events.jsonl" in record["seal"]["records"]

    assert main(["restore", reader.id]) == 0
    assert trash.journal_path().read_bytes().startswith(first)
    assert ops(store) == [("trashed", reader.id), ("restored", reader.id)]


def test_half_a_line_in_the_journal_costs_only_that_line(store):
    reader = make_run()
    trash.journal_path().write_bytes(b'{"op":"trashed","tra')  # what a crash leaves
    assert main(["rm", reader.id]) == 0
    assert ops(store) == [("trashed", reader.id)]


# --- the seal ------------------------------------------------------------------------------


def test_a_record_that_changed_in_the_trash_is_not_restored_unasked(store, capsys):
    reader = make_run()
    assert main(["rm", reader.id]) == 0
    trashed = trash_dir() / reader.id
    with open(trashed / "metrics" / "scalars.jsonl", "ab") as handle:
        handle.write(b'{"step":99,"t":1,"m":{"loss":0}}\n')
    (trashed / "config.json").unlink()
    (trashed / "extra.txt").write_text("not part of the run", encoding="utf-8")

    with pytest.raises(trash.TrashChanged) as caught:
        trash.restore(reader.id)
    assert caught.value.changes == [
        "config.json: missing",
        "extra.txt: added",
        "metrics/scalars.jsonl: changed",
    ]
    assert main(["restore", reader.id]) == 1
    assert "metrics/scalars.jsonl: changed" in capsys.readouterr().err
    assert list_runs() == [] and trashed.is_dir(), "a refused restore moves nothing"
    assert ops(store) == [("trashed", reader.id)]

    assert main(["restore", reader.id, "--allow-changed"]) == 0
    assert "3 file(s) of its record changed" in capsys.readouterr().out
    event = RunReader(reader.paths.root).events()[-1]
    assert event["verified"] is False and "config.json: missing" in event["changed"]


def test_checkpoints_are_sealed_by_name_and_size_and_their_manifest_by_content(store):
    reader = make_run()
    # A run started in a repository with uncommitted changes holds their diff as an artifact.
    empty = trash.seal(reader.paths.root)["payload"]
    checkpoint = reader.paths.checkpoints_dir / "step-3.pt"
    checkpoint.write_bytes(b"w" * 64)
    reader.paths.checkpoint_manifest.write_text('{"file":"step-3.pt"}\n', encoding="utf-8")
    sealed = trash.seal(reader.paths.root)
    assert "checkpoints/manifest.jsonl" in sealed["records"]
    assert "checkpoints/step-3.pt" not in sealed["records"]
    assert sealed["payload"]["files"] == empty["files"] + 1
    assert sealed["payload"]["bytes"] == empty["bytes"] + 64

    checkpoint.write_bytes(b"w" * 65)
    assert trash.seal_differences(sealed, trash.seal(reader.paths.root)) == [
        "checkpoint and artifact files: names or sizes changed"
    ]


def test_a_run_trashed_before_there_was_a_journal_is_restored_unchecked(store, capsys):
    reader = make_run()
    trash_dir().mkdir(parents=True)
    reader.paths.root.rename(trash_dir() / reader.id)  # what `tt rm` used to do

    (entry,) = trash.entries()
    assert entry["sealed"] is False and entry["why"] is None and entry["restorable"]
    assert main(["restore", reader.id]) == 0
    assert "no seal was taken" in capsys.readouterr().out
    assert RunReader(reader.paths.root).events()[-1]["verified"] is None


# --- a run of the same id in the store -----------------------------------------------------


def _same_id_in_store(reader: RunReader, marker: str) -> None:
    atomic_write_json(reader.paths.run_json, {"id": reader.id, "name": marker})
    atomic_write_json(reader.paths.status_json, {"state": "finished"})


def test_restore_does_not_write_over_a_run_in_the_store(store, capsys):
    reader = make_run("original")
    assert main(["rm", reader.id]) == 0
    _same_id_in_store(reader, "newer")

    assert main(["restore", reader.id]) == 1
    assert "--force swaps the two" in capsys.readouterr().err
    assert RunReader(reader.paths.root).meta()["name"] == "newer"
    assert (trash_dir() / reader.id).is_dir()

    assert main(["restore", reader.id, "--force"]) == 0
    assert f"is in the trash as {reader.id}.2" in capsys.readouterr().out
    assert RunReader(reader.paths.root).meta()["name"] == "original"
    assert [p.name for p in trash_dir().iterdir()] == [f"{reader.id}.2"]
    assert RunReader(trash_dir() / f"{reader.id}.2").meta()["name"] == "newer"
    assert RunReader(reader.paths.root).events()[-1]["replaced"] == f"{reader.id}.2"
    # The displaced copy is sealed like any other, and can be swapped back.
    assert trash.journal()[-2]["why"] == "restore" and "seal" in trash.journal()[-2]
    assert main(["restore", f"{reader.id}.2", "--force"]) == 0
    assert RunReader(reader.paths.root).meta()["name"] == "newer"


def test_a_swap_that_fails_half_way_is_undone(store, monkeypatch):
    reader = make_run("original")
    assert main(["rm", reader.id]) == 0
    _same_id_in_store(reader, "newer")
    before = trash.journal_path().read_bytes()
    rename = Path.rename

    def failing(source, target):
        if source.parent.name == "trash" and source.name == reader.id:
            raise OSError("the second move failed")
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", failing)
    with pytest.raises(OSError, match="the second move failed"):
        trash.restore(reader.id, force=True)
    assert RunReader(reader.paths.root).meta()["name"] == "newer", "the store copy is back"
    assert [p.name for p in trash_dir().iterdir()] == [reader.id]
    assert trash.journal_path().read_bytes() == before, "nothing happened, so nothing is written"


def test_a_run_whose_supervisor_may_still_write_is_never_displaced(store):
    reader = make_run()
    assert main(["rm", reader.id]) == 0
    atomic_write_json(reader.paths.run_json, {"id": reader.id})
    # The script has called finish(); its supervisor has yet to write the exit code.
    status = {"state": "finished", "supervisor_pid": os.getpid()}
    atomic_write_json(reader.paths.status_json, status)
    with pytest.raises(RuntimeError, match="still running"):
        trash.restore(reader.id, force=True)
    assert (trash_dir() / reader.id).is_dir() and reader.paths.status_json.is_file()


def test_a_run_resumed_after_the_callers_check_is_not_moved(store):
    reader = make_run()
    # As `tt rm` would find it had it checked before the run was resumed: the move asks again.
    status = {"state": "created", "supervisor_pid": os.getpid()}
    atomic_write_json(reader.paths.status_json, status)
    with pytest.raises(trash.RunInUse, match="still running"):
        trash.move_to_trash(reader.paths.root)
    assert reader.paths.root.is_dir() and not list(trash_dir().glob("*"))


def test_a_process_that_has_ended_and_was_never_collected_holds_nothing(monkeypatch):
    from training_tracker.store import reader as reader_module

    status = {"state": "finished", "supervisor_pid": os.getpid()}
    assert reader_module.run_being_written(status)
    assert not reader_module._ended_unreaped(os.getpid())
    monkeypatch.setattr(reader_module, "_ended_unreaped", lambda pid: True)
    assert not reader_module.run_being_written(status)


def test_a_running_run_is_never_displaced(store):
    reader = make_run()
    assert main(["rm", reader.id]) == 0
    atomic_write_json(reader.paths.run_json, {"id": reader.id})
    atomic_write_json(reader.paths.status_json, {"state": "running", "pid": os.getpid()})
    with pytest.raises(RuntimeError, match="still running"):
        trash.restore(reader.id, force=True)
    assert (trash_dir() / reader.id).is_dir() and reader.paths.status_json.is_file()


def test_a_forced_import_seals_what_it_replaces_and_restore_brings_it_back(store, tmp_path):
    reader = make_run("local")
    (reader.paths.root / "mine.txt").write_text("local only", encoding="utf-8")
    packed = tmp_path / "bundle.zip"
    with zipfile.ZipFile(packed, "w") as archive:
        archive.writestr("run/run.json", json.dumps({"id": reader.id, "name": "from the bundle"}))
        archive.writestr("run/launch.json", "{}")
    import_run(packed, force=True)
    (record,) = trash.journal()
    assert record["why"] == "import" and "mine.txt" in record["seal"]["records"]

    done = trash.restore(reader.id, force=True)
    assert done["verified"] is True and done["replaced"] == f"{reader.id}.2"
    assert (reader.paths.root / "mine.txt").read_text(encoding="utf-8") == "local only"
    assert RunReader(trash_dir() / f"{reader.id}.2").meta()["name"] == "from the bundle"


# --- finding and listing -------------------------------------------------------------------


def test_the_trash_is_listed_and_a_run_found_by_part_of_its_name(store, capsys):
    reader = make_run("first")
    assert main(["restore"]) == 0
    assert "is empty" in capsys.readouterr().out

    assert main(["rm", reader.id]) == 0
    capsys.readouterr()
    assert main(["restore"]) == 0
    listed = capsys.readouterr().out
    assert reader.id in listed and "removed with tt rm" in listed and "30 days" in listed

    assert main(["restore", "--json"]) == 0
    (entry,) = json.loads(capsys.readouterr().out)
    assert entry["name"] == reader.id and entry["run_name"] == "first" and entry["sealed"]
    assert 29.9 < entry["days_left"] <= 30

    assert main(["restore", reader.id[-4:], "--json"]) == 0
    (done,) = json.loads(capsys.readouterr().out)
    assert done == {
        "run_id": reader.id,
        "trash": reader.id,
        "verified": True,
        "changed": [],
        "replaced": None,
    }


def test_two_copies_of_one_run_must_be_named_exactly(store, capsys):
    reader = make_run()
    assert main(["rm", reader.id]) == 0
    _same_id_in_store(reader, "second copy")
    assert main(["rm", reader.id]) == 0

    assert main(["restore", reader.id[-4:]]) == 4
    error = capsys.readouterr().err
    assert "more than one run in the trash" in error and f"{reader.id}.2" in error
    assert main(["restore", "no-such-run"]) == 3
    assert main(["restore", f"{reader.id}.2"]) == 0
    assert RunReader(reader.paths.root).meta()["name"] == "second copy"


def test_what_is_not_a_run_is_listed_and_not_restored(store):
    (trash_dir() / "20200101-000000-aaaa").mkdir(parents=True)
    (trash_dir() / "notes").mkdir()
    (trash_dir() / "loose.txt").write_text("x", encoding="utf-8")
    assert [(e["name"], e["restorable"]) for e in trash.entries()] == [
        ("20200101-000000-aaaa", False),
        ("notes", False),
    ]
    with pytest.raises(ValueError, match="not a run directory"):
        trash.restore("20200101-000000-aaaa")


# --- the lock ------------------------------------------------------------------------------

_HOLD = (
    "import sys; sys.path.insert(0, sys.argv[1]);"
    "from pathlib import Path; from training_tracker.store import trash\n"
    "with trash.store_lock(Path(sys.argv[2])):\n"
    "    print('held', flush=True); sys.stdin.read()\n"
)


def test_one_command_at_a_time_holds_the_lock_and_a_killed_one_leaves_none(store):
    """Another process holds it, as another `tt` command would."""
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD, str(SRC), str(store)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(trash.StoreBusy):
            with trash.store_lock(store, timeout=0.3):
                pass
        reader = make_run()
        with pytest.raises(trash.StoreBusy):
            trash.move_to_trash(reader.paths.root, "rm", store)
        assert reader.paths.root.is_dir(), "a command that could not get the lock moved nothing"
    finally:
        holder.kill()
        holder.wait()
        holder.stdout.close()
        holder.stdin.close()
    # The lock is the operating system's: it went with the process.
    with trash.store_lock(store, timeout=5):
        pass


def test_tt_rm_says_so_when_the_store_is_busy(store, capsys, monkeypatch):
    reader = make_run()

    def busy(*args, **kwargs):
        raise trash.StoreBusy("another tt command is moving runs in or out of the trash")

    monkeypatch.setattr(trash, "store_lock", busy)
    assert main(["rm", reader.id]) == 1
    assert "was not moved" in capsys.readouterr().err and reader.paths.root.is_dir()


# --- tt gc ---------------------------------------------------------------------------------


def _age(path: Path, days: float) -> None:
    then = path.stat().st_mtime - days * _DAY
    os.utime(path, (then, then))


def test_gc_writes_down_what_it_deleted(store):
    reader = make_run()
    assert main(["rm", reader.id]) == 0
    _age(trash_dir() / reader.id, 45)
    done = gc.apply(gc.plan(store), store)
    assert done["trash"] == 1 and not (trash_dir() / reader.id).exists()
    assert ops(store) == [("trashed", reader.id), ("purged", reader.id)]
    assert trash.entries() == []


def test_gc_leaves_a_run_that_came_to_the_trash_after_the_plan(store):
    reader = make_run()
    assert main(["rm", reader.id]) == 0
    _age(trash_dir() / reader.id, 45)
    found = gc.plan(store)
    assert [item["name"] for item in found["trash"]] == [reader.id]

    # Restored, and removed again under the same name: this one has waited no days.
    assert main(["restore", reader.id]) == 0
    assert main(["rm", reader.id]) == 0
    done = gc.apply(found, store)
    assert done["trash"] == 0 and (trash_dir() / reader.id / "run.json").is_file()
    assert done["skipped"] == [
        {"trash": reader.id, "why": "it came to the trash after the plan was made"}
    ]


def test_read_jsonl_sees_the_journal_as_plain_lines(store):
    reader = make_run()
    assert main(["rm", reader.id]) == 0
    raw = trash.journal_path().read_bytes()
    assert raw.endswith(b"\n") and b"\r" not in raw
    assert read_jsonl(trash.journal_path()) == trash.journal()
    assert runs_dir().is_dir()
