"""Regressions for queue recovery and transactional store updates."""

import argparse
import json
import os
import zipfile
from types import SimpleNamespace

import pytest

from training_tracker._util import atomic_write_json, read_json, read_jsonl
from training_tracker.launcher import queue, queue_cli
from training_tracker.launcher.supervisor import LaunchRequest
from training_tracker.paths import queue_dir, runs_dir
from training_tracker.server.indexer import Indexer
from training_tracker.store import bundle as bundle_module
from training_tracker.store.bundle import import_run
from training_tracker.store.reader import RunReader, list_runs
from training_tracker.store.writer import JsonlWriter


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_HOME", str(tmp_path / "store"))
    return tmp_path / "store"


def test_private_queue_executes_original_request(home, tmp_path, monkeypatch):
    monkeypatch.setattr(queue.settings, "load", lambda: {"capture.host_details": False})
    request = LaunchRequest(command=["python", "quick.py"])
    job = queue.add(request, cwd=tmp_path)

    def launch(request):
        assert os.getcwd() == str(tmp_path)
        assert request.command == ["python", "quick.py"]
        return SimpleNamespace(run_id=request.run_id, state="finished", exit_code=0)

    monkeypatch.setattr(queue, "launch", launch)
    assert queue.run_worker()[0]["state"] == "done"
    assert "cwd" not in queue.get(job["id"])


def test_failed_queue_note(home, capsys):
    job = queue.add(LaunchRequest(command=["python"]))
    job.update(state="failed", note="failure " * 30)
    queue._save(job)
    queue_cli._queue_ls(argparse.Namespace(all=True, json=False))
    output = capsys.readouterr().out
    assert "failure" in output and "..." in output
    assert job["note"] not in output
    queue_cli._queue_ls(argparse.Namespace(all=True, json=True))
    assert json.loads(capsys.readouterr().out)[0]["note"] == job["note"]


def test_fresh_empty_lock_is_held(home):
    queue_dir().mkdir(parents=True)
    queue._lock_path().touch()
    with pytest.raises(RuntimeError, match="held"):
        queue._acquire_lock()
    assert queue._lock_path().read_bytes() == b""


@pytest.mark.parametrize("key", ["pid", "supervisor_pid"])
def test_recovery_refuses_surviving_process(home, key, monkeypatch):
    job = queue.add(LaunchRequest(command=["python"]))
    run_id = "20260101-000000-abcd"
    job.update(state="running", run_id=run_id)
    queue._save(job)
    atomic_write_json(runs_dir() / run_id / "status.json", {key: os.getpid()})
    with pytest.raises(RuntimeError, match=f"tt stop {run_id}"):
        queue.run_worker()
    assert queue.get(job["id"])["state"] == "running"
    monkeypatch.setattr(queue, "run_process_alive", lambda pid, status: False)
    assert queue.run_worker() == []
    assert queue.get(job["id"])["state"] == "failed"


def test_writer_separates_crash_fragment(tmp_path):
    path = tmp_path / "scalars.jsonl"
    path.write_bytes(b'{"broken":')
    JsonlWriter(path).write({"step": 1})
    assert read_jsonl(path) == [{"step": 1}]


def make_run(home):
    root = runs_dir(home) / "20260101-000000-abcd"
    atomic_write_json(root / "run.json", {"id": root.name, "created": 0})
    atomic_write_json(root / "status.json", {"state": "running"})
    writer = JsonlWriter(RunReader(root).paths.scalars)
    for step in range(5):
        writer.write({"step": step, "t": step + 1, "m": {"loss": step}})
    return RunReader(root)


@pytest.mark.parametrize("incremental", [False, True, "first_poll"])
def test_index_resume_matches_reader(home, incremental):
    index = Indexer(home)
    if incremental == "first_poll":
        index.poll()
    reader = make_run(home)
    if incremental is True:
        index.poll()
    JsonlWriter(reader.paths.events).write({"type": "resume", "from_step": 3, "t": 10})
    for step in (3, 4):
        JsonlWriter(reader.paths.scalars).write({"step": step, "t": 11 + step, "m": {"loss": 9}})
    if incremental:
        messages = index.poll()
        if incremental is True:
            points = [r for m in messages if m["type"] == "scalars" for r in m["records"]]
            assert [r["step"] for r in points] == [3, 4]
    else:
        index.rebuild()
    assert len(reader.scalars()) == 5
    assert index.series(reader.id)["loss"]["step"] == [0, 1, 2, 3, 4]
    index.close()


def test_index_rereads_shorter_file(home):
    reader = make_run(home)
    index = Indexer(home)
    index.poll()
    reader.paths.scalars.write_text('{"step":9,"t":20,"m":{"loss":7}}\n', encoding="utf-8")
    index.poll()
    assert index.series(reader.id)["loss"]["step"] == [9]
    index.close()


def test_index_skips_records_that_are_not_points(home):
    """An imported or pulled run can hold any JSON; one bad line must not stop the server."""
    reader = make_run(home)
    bad = ["null", "5", '{"step":1e999}', '{"step":1e30,"m":{"loss":1}}', '{"m":[1]}']
    bad.append('{"step":"x","t":1,"m":{"loss":1}}')
    good = '{"step":5,"t":6,"m":{"loss":0.5}}'
    with open(reader.paths.scalars, "a", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join([*bad, good]) + "\n")
    with open(reader.paths.events, "a", encoding="utf-8", newline="\n") as handle:
        handle.write('null\n7\n{"type":"note","t":1}\n')
    reader.paths.system.parent.mkdir(parents=True, exist_ok=True)
    lines = ["null", '{"t":"soon"}', '{"t":1,"m":{"gpu/util":50}}']
    reader.paths.system.write_text("\n".join(lines) + "\n", encoding="utf-8")
    index = Indexer(home)
    messages = index.poll(True)
    assert not [m for m in messages if m["type"] == "error"]
    assert index.series(reader.id)["loss"]["step"] == [0, 1, 2, 3, 4, 5]
    index.rebuild()
    assert index.series(reader.id)["loss"]["step"] == [0, 1, 2, 3, 4, 5]
    index.close()


def test_a_run_that_fails_to_index_keeps_no_half_read_offsets(home, monkeypatch):
    reader = make_run(home)
    index = Indexer(home)
    build = Indexer._build_row
    monkeypatch.setattr(Indexer, "_build_row", lambda *a, **k: (_ for _ in ()).throw(TypeError()))
    assert [m["type"] for m in index.poll(True)] == ["error"]
    # The points were read and then the run failed: the next poll must read them again.
    monkeypatch.setattr(Indexer, "_build_row", build)
    index.poll(True)
    assert index.series(reader.id)["loss"]["step"] == [0, 1, 2, 3, 4]
    index.close()


def bundle(path, run_id):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("run/run.json", json.dumps({"id": run_id}))
        archive.writestr("run/launch.json", '{"command":["untrusted"]}')
        archive.writestr("run/payload.txt", "unique-payload")
    return path


def _imported_events(reader):
    return [event for event in reader.events() if event.get("type") == "imported"]


def test_bad_crc_preserves_existing_run(home, tmp_path):
    reader = make_run(home)
    atomic_write_json(reader.paths.launch_json, {"command": ["original"]})
    before = {
        p.relative_to(reader.paths.root): p.read_bytes()
        for p in reader.paths.root.rglob("*")
        if p.is_file()
    }
    path = bundle(tmp_path / "bad.zip", reader.id)
    path.write_bytes(path.read_bytes().replace(b"unique-payload", b"broken-payload"))
    with pytest.raises(ValueError, match="CRC"):
        import_run(path, home, force=True)
    after = {
        p.relative_to(reader.paths.root): p.read_bytes()
        for p in reader.paths.root.rglob("*")
        if p.is_file()
    }
    assert after == before
    assert sorted(p.name for p in runs_dir(home).iterdir()) == [reader.id]


def test_forced_import_replaces_a_run_its_live_supervisor_has_done_with(home, tmp_path):
    reader = make_run(home)
    # A queue worker supervises its jobs itself and goes on to the next one. The exit code
    # in the status is not enough; the worker says when it has written for the last time.
    status = {"state": "failed", "supervisor_pid": os.getpid(), "supervisor_done": True}
    atomic_write_json(reader.paths.status_json, status)
    import_run(bundle(tmp_path / "good.zip", reader.id), home, force=True)


def test_an_exit_code_alone_does_not_say_the_supervisor_is_done():
    from training_tracker.store.reader import run_being_written

    # The supervisor writes the exit code and then the record of a script that never
    # called the SDK. Only its own word ends the wait.
    status = {"state": "finished", "supervisor_pid": os.getpid(), "exit_code": 0}
    assert run_being_written(status)
    assert not run_being_written({**status, "supervisor_done": True})


def test_a_run_recorded_on_another_machine_is_not_judged_by_this_machines_processes(home):
    from training_tracker.store.reader import run_being_written

    status = {"state": "running", "pid": os.getpid()}
    assert run_being_written(status)
    assert not run_being_written({**status, "host": "another-machine.example"})


def test_forced_import_replaces_a_run_its_live_process_has_finished(home, tmp_path):
    reader = make_run(home)
    # A notebook that has finished a run stays alive and writes nothing more to it.
    atomic_write_json(reader.paths.status_json, {"state": "finished", "pid": os.getpid()})
    import_run(bundle(tmp_path / "good.zip", reader.id), home, force=True)


@pytest.mark.parametrize(
    "status",
    [
        {"state": "running", "pid": os.getpid()},
        # Before the script calls tt.init(): the supervisor has recorded itself and the child.
        {"state": "created", "supervisor_pid": os.getpid()},
        # The supervisor is gone and the training process is not.
        {"state": "running", "supervisor_pid": 2**30, "pid": os.getpid()},
        # The script has called finish() and is still cleaning up: its supervisor will
        # write the status once more when it exits.
        {"state": "finished", "supervisor_pid": os.getpid()},
    ],
)
def test_forced_import_refuses_a_run_that_is_still_running(home, tmp_path, status):
    reader = make_run(home)
    # This test's own process stands in for a training process that is alive.
    atomic_write_json(reader.paths.status_json, status)
    before = sorted(p.name for p in reader.paths.root.rglob("*"))
    with pytest.raises(FileExistsError, match="still running"):
        import_run(bundle(tmp_path / "good.zip", reader.id), home, force=True)
    assert sorted(p.name for p in reader.paths.root.rglob("*")) == before
    assert not _imported_events(RunReader(reader.paths.root))


def test_forced_import_does_not_follow_existing_symlink(home, tmp_path):
    reader = make_run(home)
    outside = tmp_path / "outside.txt"
    outside.write_text("untouched", encoding="utf-8")
    try:
        (reader.paths.root / "payload.txt").symlink_to(outside)
    except OSError:
        pytest.skip("symbolic links are unavailable")
    import_run(bundle(tmp_path / "good.zip", reader.id), home, force=True)
    assert outside.read_text(encoding="utf-8") == "untouched"
    assert not (reader.paths.root / "payload.txt").is_symlink()


def test_failed_swap_restores_old_run(home, tmp_path, monkeypatch):
    reader = make_run(home)
    path = bundle(tmp_path / "good.zip", reader.id)
    original = type(path).rename

    def rename(source, target):
        if source.parent.name == "staging":
            raise OSError("swap failed")
        return original(source, target)

    monkeypatch.setattr(type(path), "rename", rename)
    before = reader.paths.run_json.read_bytes()
    with pytest.raises(OSError, match="swap failed"):
        import_run(path, home, force=True)
    assert reader.paths.run_json.read_bytes() == before
    assert sorted(p.name for p in runs_dir(home).iterdir()) == [reader.id]


def test_a_bundle_is_never_unpacked_where_runs_are_listed(home, tmp_path, monkeypatch):
    """While a bundle is being unpacked it still holds its recorded command.

    A directory under `runs/` that has a launch.json is listed as a run, so the
    unpacking happens elsewhere, and nothing is left there afterwards.
    """
    reader = make_run(home)
    seen = []
    original = bundle_module._mark_imported

    def spy(paths):
        seen.append(paths.root)
        assert all(run.paths.root != paths.root for run in list_runs(home))
        return original(paths)

    monkeypatch.setattr(bundle_module, "_mark_imported", spy)
    import_run(bundle(tmp_path / "good.zip", reader.id), home, force=True)
    assert seen and all(runs_dir(home) not in root.parents for root in seen)
    assert sorted(p.name for p in runs_dir(home).iterdir()) == [reader.id]
    assert list((home / "staging").iterdir()) == []


def test_a_forced_import_sends_the_replaced_run_to_the_trash(home, tmp_path):
    reader = make_run(home)
    atomic_write_json(reader.paths.launch_json, {"command": ["original"]})
    (reader.paths.root / "mine.txt").write_text("local only", encoding="utf-8")
    import_run(bundle(tmp_path / "good.zip", reader.id), home, force=True)
    # The bundle's files are not mixed with the old run's.
    assert not (reader.paths.root / "mine.txt").exists()
    trashed = home / "trash" / reader.id
    assert (trashed / "mine.txt").read_text(encoding="utf-8") == "local only"
    assert read_json(trashed / "launch.json") == {"command": ["original"]}
    # The new copy says which entry of the trash it took the place of.
    assert _imported_events(RunReader(reader.paths.root))[-1]["replaced"] == reader.id
    # A second forced import does not overwrite what is already in the trash.
    import_run(bundle(tmp_path / "again.zip", reader.id), home, force=True)
    assert sorted(p.name for p in (home / "trash").iterdir()) == [reader.id, f"{reader.id}.2"]
    assert _imported_events(RunReader(reader.paths.root))[-1]["replaced"] == f"{reader.id}.2"


def test_a_first_import_replaces_nothing(home, tmp_path):
    reader = import_run(bundle(tmp_path / "good.zip", "20260101-000000-abcd"), home)
    assert "replaced" not in _imported_events(reader)[-1]
    assert not (home / "trash").exists() or not list((home / "trash").iterdir())


def test_tt_import_says_where_the_replaced_copy_went(home, tmp_path, capsys):
    from training_tracker.launcher import cli

    reader = make_run(home)
    packed = str(bundle(tmp_path / "good.zip", reader.id))
    with pytest.raises(SystemExit, match="already in the store"):
        cli.main(["import", packed])
    assert cli.main(["import", packed, "--force"]) == 0
    out = capsys.readouterr().out
    assert f"imported {reader.id}" in out
    assert f"is in the trash as {reader.id}" in out


def test_a_finished_run_does_not_hold_the_queue(home):
    """A job left `running` whose run reached a final state is recovered,
    even if some process now has the pid that the run recorded."""
    job = queue.add(LaunchRequest(command=["python"]))
    run_id = "20260101-000000-abcd"
    job.update(state="running", run_id=run_id)
    queue._save(job)
    atomic_write_json(
        runs_dir() / run_id / "status.json", {"state": "finished", "pid": os.getpid()}
    )
    assert queue.run_worker() == []
    assert queue.get(job["id"])["state"] == "failed"
