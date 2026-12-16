"""Machine-stop evidence uses damaged temporary files and fake sync calls."""

import os
import stat

import pytest

import training_tracker as tt
from training_tracker._util import read_jsonl, unreadable_jsonl_tail
from training_tracker.sdk.checkpoints import CheckpointManager
from training_tracker.store import RunReader, lineage
from training_tracker.store.diagnose import _checkpoint_check, _completion


@pytest.mark.parametrize("tail", [b"", b"{}", b"\x00" * 500, b"bad\n", b"bad\n\x00" * 9000])
def test_unreadable_tail(tmp_path, tail):
    path = tmp_path / "record.jsonl"
    path.write_bytes(b'{"ok":true}\n' + tail)
    assert unreadable_jsonl_tail(path) == len(tail)


def test_sync_order(tmp_path, monkeypatch):
    import training_tracker.sdk.checkpoints as checkpoints

    order = []
    manager = CheckpointManager(tmp_path)
    replace = checkpoints._replace
    write = manager._manifest.write
    monkeypatch.setattr(
        os,
        "fsync",
        lambda fd: order.append("directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"),
    )
    monkeypatch.setattr(
        checkpoints, "_replace", lambda a, b: (order.append("rename"), replace(a, b))
    )
    monkeypatch.setattr(manager._manifest, "write", lambda e: (order.append("manifest"), write(e)))
    manager.save({}, 1)
    # Each manifest line waits for the disk too: an older checkpoint is removed on its strength.
    assert order == ["file", "rename"] + ([] if os.name == "nt" else ["directory"]) + [
        "manifest",
        "file",
        "manifest",
        "file",
    ]


def test_sync_failure_warns_once(tmp_path, monkeypatch, capsys):
    def refused(fd):
        raise OSError("unsupported")

    monkeypatch.setattr(os, "fsync", refused)
    manager = CheckpointManager(tmp_path)
    manager.save({}, 1)
    manager.save({}, 2)
    assert capsys.readouterr().err.count("checkpoint sync failed") == 1
    assert len(read_jsonl(manager.manifest_path)) == 3
    # A disk that will not sync still has its checkpoints counted.
    assert [entry["step"] for entry in manager.entries()] == [1, 2]


def test_damaged_resume_and_manifest_tail(store, monkeypatch, capsys):
    run = tt.init(project="p", argv=[])
    run.checkpoints.configure(keep_last=0, best_metric="loss")
    paths = [run.checkpoints.save({}, step, metrics={"loss": 1 / step}) for step in (1, 2, 3)]
    run.finish(status="failed")
    paths[-1].write_bytes(b"")
    unknown = paths[-1].with_name("step-000000004.pt")
    unknown.write_bytes(b"")
    manifest = run.checkpoints.manifest_path
    with open(manifest, "ab") as handle:
        handle.write(b"\x00" * 500)
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = tt.init(project="p", argv=[])
    manager = resumed.checkpoints.configure(best_metric="loss", keep_last=1)
    assert manager.latest() == paths[1]
    assert manager.latest_step() == 2
    assert manager.best() == paths[1]
    assert [e["step"] for e in manager.entries()] == [1, 2]
    assert manager.damaged()[0]["size_found"] == 0
    assert paths[-1].exists()
    assert paths[-1].name in capsys.readouterr().err
    events = [e for e in read_jsonl(resumed.paths.events) if e["type"] == "checkpoint_damaged"]
    assert len(events) == 1
    assert events[0]["size_found"] == 0 and events[0]["recorded_size"] > 0
    manager.save({}, 5)
    assert paths[-1].exists() and paths[1].exists()
    assert CheckpointManager(manager.directory).latest_step() == 5
    assert any(e.get("step") == 5 for e in read_jsonl(manifest))
    resumed.finish()


def test_verify_and_diagnose_damage(store, monkeypatch):
    run = tt.init(project="p", argv=[])
    run.checkpoints.configure(keep_last=0)
    first = run.checkpoints.save({}, 1)
    damaged = run.checkpoints.save({}, 2)
    missing = run.checkpoints.save({}, 3)
    run.finish(status="failed")
    damaged.write_bytes(b"")
    missing.unlink()
    (damaged.parent / "unknown.pt").write_bytes(b"x")
    for path in (run.paths.checkpoint_manifest, run.paths.events, run.paths.scalars):
        with open(path, "ab") as handle:
            handle.write(b"\x00" * 500)
    reader = RunReader(run.dir)
    hash_file = lineage.sha256_file

    def checked_hash(path):
        assert path != damaged, "a size mismatch needs no hashing"
        return hash_file(path)

    monkeypatch.setattr(lineage, "sha256_file", checked_hash)
    result = lineage.verify(reader)
    text = "\n".join(result["problems"])
    assert text.count("last 500 bytes") == 3
    assert "retention may have removed" in text
    assert "unknown.pt: not recorded in the manifest (1 bytes)" in text
    assert f"{damaged.name}: size is 0 bytes, recorded as" in text
    check = _checkpoint_check(reader, 2)
    assert "damaged" in check["text"] and check["nearest"]["file"] == first.name
    nearby = _checkpoint_check(reader, 4)
    assert "damaged" in nearby["text"] and nearby["nearest"]["file"] == first.name
    info = {"state": "failed", "duration_s": None, "started_at": None, "ended_at": None}
    facts = _completion(reader, info)["facts"]
    assert len([f for f in facts if f["id"] == "machine_stop"]) == 3
    run.paths.events.write_bytes(b'{"partial":')
    facts = _completion(reader, info)["facts"]
    assert not any(f["id"] == "machine_stop" and f["source"] == "events.jsonl" for f in facts)


def test_old_manifest_without_size(tmp_path):
    from training_tracker.store.writer import JsonlWriter

    (tmp_path / "old.pt").write_bytes(b"")
    JsonlWriter(tmp_path / "manifest.jsonl").write({"file": "old.pt", "step": 1})
    manager = CheckpointManager(tmp_path)
    assert manager.latest_step() == 1
    assert not manager.damaged()


def test_retention_does_not_count_damage(tmp_path):
    manager = CheckpointManager(tmp_path, keep_last=0)
    paths = [manager.save({}, step) for step in (1, 2, 3)]
    paths[-1].write_bytes(b"")
    reopened = CheckpointManager(tmp_path, keep_last=2)
    reopened.save({}, 4)
    assert [e["step"] for e in reopened.entries()] == [2, 4]
    assert paths[-1].exists()
    assert paths[1].exists()


@pytest.mark.parametrize(
    "state,exit_code,expected",
    [
        ("stale", None, True),
        ("failed", None, True),
        ("failed", 1, False),
        ("finished", None, False),
    ],
)
def test_machine_stop_log_evidence(store, monkeypatch, state, exit_code, expected):
    run = tt.init(project="p", argv=[])
    run.finish()
    (run.dir / "stdout.log").write_bytes(b"last complete log line\n" + b"\x00" * 9000)
    reader = RunReader(run.dir)
    monkeypatch.setattr(reader, "status", lambda: {"exit_code": exit_code})
    info = {"state": state, "duration_s": None, "started_at": None, "ended_at": None}
    facts = _completion(reader, info)["facts"]
    evidence = [f for f in facts if f["id"] == "machine_stop"]
    assert bool(evidence) == expected
    if expected:
        assert evidence[0]["source"] == "stdout.log"
        assert "9000 bytes" in evidence[0]["text"]
