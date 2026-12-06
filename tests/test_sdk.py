"""The logging SDK: config, logging, timing, checkpoints, resume, stop."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import time

import pytest

import training_tracker as tt
from training_tracker.sdk.checkpoints import CheckpointManager
from training_tracker.sdk.config import Config, parse_value, redact, resolve_config, split_argv
from training_tracker.sdk.timing import StepTimer
from training_tracker.settings import global_config_path
from training_tracker.store import RunReader, validate_run_dir

# --- config ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3e-4", 3e-4),
        ("16", 16),
        ("true", True),
        ("False", False),
        ("null", None),
        ("None", None),
        ("[1, 2]", [1, 2]),
        ('"quoted"', "quoted"),
        ("adam", "adam"),
        ("D:/data/x", "D:/data/x"),
    ],
)
def test_parse_value(text, expected):
    assert parse_value(text) == expected


def test_split_argv_picks_overrides_and_config_file():
    overrides, config_file = split_argv(
        ["train.py", "lr=3e-4", "--config", "c.toml", "optim.wd=0.1", "--flag", "name=a=b"]
    )
    assert overrides == [("lr", 3e-4), ("optim.wd", 0.1), ("name", "a=b")]
    assert config_file == "c.toml"


def test_resolution_order_defaults_then_file_then_overrides(tmp_path):
    config_file = tmp_path / "c.toml"
    config_file.write_text('lr = 0.5\n[optim]\nname = "sgd"\n', encoding="utf-8")
    resolved, sources = resolve_config(
        {"lr": 0.1, "epochs": 3, "optim": {"name": "adam", "wd": 0.0}},
        ["--config", str(config_file), "optim.wd=0.01", "brand_new=1"],
    )
    assert resolved == {
        "lr": 0.5,
        "epochs": 3,
        "optim": {"name": "sgd", "wd": 0.01},
        "brand_new": 1,
    }
    assert sources["unknown_keys"] == ["brand_new"]


def test_dataclass_defaults():
    @dataclasses.dataclass
    class Defaults:
        lr: float = 0.1
        layers: int = 2

    resolved, _ = resolve_config(Defaults(), ["layers=4"])
    assert resolved == {"lr": 0.1, "layers": 4}


def test_config_is_frozen_and_supports_attribute_and_dotted_access():
    config = Config({"lr": 0.1, "optim": {"wd": 0.0}})
    assert config.lr == 0.1 and config.optim.wd == 0.0
    assert config["optim.wd"] == 0.0 and config.get("missing", 7) == 7
    with pytest.raises(AttributeError):
        config.lr = 1.0
    with pytest.raises(AttributeError):
        _ = config.nope


def test_redact_hides_credentials_but_not_lookalikes():
    redacted = redact(
        {"api_key": "abc", "hf_token": "xyz", "monkey": "banana", "nested": {"password": "p"}}
    )
    assert redacted["api_key"] == "<redacted>" and redacted["hf_token"] == "<redacted>"
    assert redacted["nested"]["password"] == "<redacted>"
    assert redacted["monkey"] == "banana"


# --- run lifecycle ---------------------------------------------------------


def test_init_log_finish_writes_a_valid_run(store):
    run = tt.init(
        project="p",
        config={"lr": 0.1, "api_key": "secret"},  # pragma: allowlist secret
        argv=["lr=0.2"],
        question="q?",
        prediction="p",
        tags=["x"],
    )
    assert run.config.lr == 0.2
    # In memory the real value is kept.
    assert run.config.api_key == "secret"  # pragma: allowlist secret
    run.log({"loss": 1.0})
    run.log({"loss": 0.5})
    run.log({"loss": 0.25}, step=10)
    run.log({"loss": 0.1})  # continues from the explicit step
    run.finish()

    reader = RunReader(run.dir)
    assert validate_run_dir(run.dir) == []
    assert reader.state() == "finished"
    assert [p[0] for p in reader.series()["loss"]] == [0, 1, 10, 11]
    assert reader.config()["api_key"] == "<redacted>"
    meta = reader.meta()
    assert meta["question"] == "q?" and meta["prediction"] == "p" and meta["tags"] == ["x"]
    provenance = reader.provenance()
    assert provenance["environment"]["python"]
    assert provenance["config_sources"]["overrides"] == {"lr": 0.2}
    assert [e["type"] for e in reader.events()] == ["run_start", "run_end"]


def test_log_accepts_tensor_like_values_and_skips_non_scalars(store, capsys):
    class Scalar:
        def item(self):
            return 2.5

    run = tt.init(project="p", argv=[])
    run.log({"a": Scalar(), "b": True, "c": "text", "d": [1, 2]})
    run.finish()
    record = json.loads(run.paths.scalars.read_text(encoding="utf-8").splitlines()[0])
    assert record["m"] == {"a": 2.5, "b": 1}
    assert "not a scalar" in capsys.readouterr().err


def test_nonfinite_values_are_stored_and_flagged_once(store):
    run = tt.init(project="p", argv=[])
    for value in (1.0, math.nan, math.nan, math.inf):
        run.log({"loss": value})
    run.finish()
    reader = RunReader(run.dir)
    raw = [json.loads(line)["m"]["loss"] for line in run.paths.scalars.read_text().splitlines()]
    assert raw == [1.0, "NaN", "NaN", "Infinity"]
    values = [v for _, _, v in reader.series()["loss"]]
    assert math.isnan(values[1]) and math.isinf(values[3])
    assert [e["type"] for e in reader.events()].count("nonfinite_metric") == 1


def test_logging_never_raises_into_the_training_loop(store):
    run = tt.init(project="p", argv=[])
    run.log(None)  # type: ignore[arg-type]
    run.log({"loss": 1.0})
    run.finish()
    run.log({"loss": 2.0})  # after finish: ignored
    assert len(RunReader(run.dir).series()["loss"]) == 1


def test_second_init_returns_the_active_run(store, capsys):
    first = tt.init(project="p", argv=[])
    second = tt.init(project="other", argv=[])
    assert second is first
    assert "already active" in capsys.readouterr().err
    first.finish()


def test_buffered_points_reach_disk_without_finish(store):
    run = tt.init(project="p", argv=[])
    run.log({"loss": 1.0})
    deadline = time.time() + 5.0
    while time.time() < deadline and not run.paths.scalars.is_file():
        time.sleep(0.1)
    assert run.paths.scalars.is_file(), "the background flusher should write within a second"
    run.finish()


def test_artifact_is_copied_and_recorded(store, tmp_path):
    source = tmp_path / "grid.png"
    source.write_bytes(b"\x89PNG fake")
    run = tt.init(project="p", argv=[])
    stored = run.log_artifact(source, step=3)
    run.finish()
    assert stored.read_bytes() == source.read_bytes()
    (entry,) = RunReader(run.dir).artifacts()
    assert entry["file"] == "grid.png" and entry["kind"] == "image" and entry["step"] == 3


def test_stop_file_is_seen_and_marks_the_run_stopped(store):
    run = tt.init(project="p", argv=[])
    assert not run.should_stop()
    run.paths.stop_file.touch()
    time.sleep(0.6)  # the check is rate-limited
    assert run.should_stop()
    run.finish()
    assert RunReader(run.dir).state() == "stopped"


def test_dataset_alias_resolves_and_is_fingerprinted(store, tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.bin").write_bytes(b"12345")
    store.mkdir(parents=True, exist_ok=True)
    global_config_path().write_text(f'[datasets]\ntoy = "{data.as_posix()}"\n', encoding="utf-8")
    run = tt.init(project="p", argv=[])
    assert run.dataset("toy") == data
    with pytest.raises(KeyError, match="unknown dataset alias"):
        run.dataset("missing")
    run.finish()
    fingerprint = RunReader(run.dir).provenance()["datasets"]["toy"]
    assert fingerprint["files"] == 1 and fingerprint["bytes"] == 5


def test_seed_is_recorded(store):
    run = tt.init(project="p", argv=[])
    generators = tt.seed_everything(7)
    run.finish()
    assert "random" in generators
    assert RunReader(run.dir).provenance()["seed"]["value"] == 7


# --- resume ----------------------------------------------------------------


def test_a_point_logged_in_one_clock_tick_with_a_checkpoint_is_after_it(store, monkeypatch):
    """Windows' clock ticks every 15.6 ms before Python 3.13, so a loop can save a
    checkpoint and log the next step at one clock reading."""
    clock = [time.time() - 100.0]  # in the past, so later tests see times move on
    monkeypatch.setattr(time, "time", lambda: clock[0])
    run = tt.init(project="p", argv=[])
    run.log({"loss": 3.0}, step=3)
    run.checkpoints.save({"w": 3}, step=4)
    run.log({"loss": 4.0}, step=4)  # logged after the checkpoint: a resume throws it away
    run.finish(status="failed")

    clock[0] += 1.0
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = tt.init(project="p", argv=[])
    resumed.log({"loss": 40.0}, step=4)
    resumed.finish()
    points = RunReader(run.dir).series()["loss"]
    assert [(p[0], p[2]) for p in points] == [(3, 3.0), (4, 40.0)]


def test_a_resume_without_host_details_compares_the_config_as_it_was_stored(store, monkeypatch):
    from training_tracker import settings
    from training_tracker.settings import global_config_path

    store.mkdir(parents=True, exist_ok=True)
    global_config_path().write_text("[capture]\nhost_details = false\n", encoding="utf-8")
    settings._forget()
    config = {"data": "/srv/private-sets/mnist"}
    run = tt.init(project="p", config=config, argv=[])
    run.finish(status="failed")
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = tt.init(project="p", config=config, argv=[])
    resumed.finish()
    events = run.paths.events.read_text(encoding="utf-8")
    assert "config_changed_on_resume" not in events and "private-sets" not in events


def test_two_threads_writing_one_file_each_use_a_temporary_file_of_their_own(tmp_path, monkeypatch):
    import threading
    from pathlib import Path

    from training_tracker._util import atomic_write_text

    both_writing = threading.Barrier(2, timeout=10)
    names, real = [], Path.write_text

    def spy(self, *args, **kwargs):
        names.append(self.name)
        both_writing.wait()  # both threads are alive here, so their names can be compared
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", spy)
    threads = [
        threading.Thread(target=atomic_write_text, args=(tmp_path / "status.json", "{}"))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(set(names)) == 2
    assert (tmp_path / "status.json").read_text(encoding="utf-8") == "{}"


def test_resume_continues_one_series_from_the_checkpoint(store, monkeypatch):
    run = tt.init(project="p", config={"lr": 0.1}, argv=[])
    for step in range(6):
        run.log({"loss": 10.0 - step}, step=step)
        if step == 3:
            run.checkpoints.save({"w": step}, step=4)  # four steps complete
    run.finish(status="failed")  # steps 4 and 5 were logged but never checkpointed

    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    time.sleep(0.05)
    resumed = tt.init(project="p", config={"lr": 0.1}, argv=[])
    assert resumed.id == run.id and resumed.resumed
    assert resumed.resume_step == 4 and resumed.step == 4
    for step in range(4, 8):
        resumed.log({"loss": 100.0 - step}, step=step)
    resumed.finish()

    reader = RunReader(run.dir)
    points = reader.series()["loss"]
    assert [p[0] for p in points] == list(range(8)), "one continuous series, no duplicates"
    assert [p[2] for p in points[4:]] == [96.0, 95.0, 94.0, 93.0], "resumed values win"
    assert reader.state() == "finished"
    assert reader.status()["resumes"] == 1
    assert "resume" in [e["type"] for e in reader.events()]


def test_resume_clears_a_stale_stop_request(store, monkeypatch):
    run = tt.init(project="p", argv=[])
    run.paths.stop_file.touch()
    run.finish()
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = tt.init(project="p", argv=[])
    assert not resumed.should_stop()
    resumed.finish()


# --- checkpoints -----------------------------------------------------------


def test_checkpoint_retention_keeps_last_k_and_best(tmp_path):
    manager = CheckpointManager(tmp_path, keep_last=2, best_metric="val", mode="min")
    losses = {1: 0.9, 2: 0.2, 3: 0.5, 4: 0.6, 5: 0.7}
    for step, loss in losses.items():
        manager.save({"step": step}, step=step, metrics={"val": loss})
    kept = sorted(e["step"] for e in manager.entries())
    assert kept == [2, 4, 5], "the last two plus the best (step 2)"
    assert manager.best().name.startswith("step-000000002")
    assert manager.latest().name.startswith("step-000000005")
    # The default saver uses PyTorch when another test has already imported it.
    suffix = ".pt" if "torch" in sys.modules else ".pkl"
    assert sorted(p.name for p in tmp_path.glob("step-*")) == [
        f"step-{s:09d}{suffix}" for s in (2, 4, 5)
    ]
    # A new manager over the same directory sees the same state.
    assert sorted(e["step"] for e in CheckpointManager(tmp_path).entries()) == [2, 4, 5]


def test_the_checkpoint_manifest_waits_for_the_disk_and_other_files_do_not(tmp_path, monkeypatch):
    from training_tracker.store import writer

    synced = []
    monkeypatch.setattr(writer.os, "fsync", lambda fd: synced.append(fd))
    writer.JsonlWriter(tmp_path / "events.jsonl").write({"a": 1})
    assert synced == []
    writer.JsonlWriter(tmp_path / "manifest.jsonl", durable=True).write({"a": 1})
    assert len(synced) == 1
    # An older checkpoint is removed on the strength of this file's newest line.
    assert CheckpointManager(tmp_path / "checkpoints")._manifest.durable is True


def test_a_session_without_the_launcher_forgets_the_last_supervisor(store, monkeypatch):
    run = tt.init(project="p", argv=[])
    run.finish(status="failed")
    status = json.loads(run.paths.status_json.read_text(encoding="utf-8"))
    status["supervisor_pid"] = os.getpid()  # as a session under `tt run` leaves it
    status["exit_code"] = 3
    run.paths.status_json.write_text(json.dumps(status), encoding="utf-8")
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = tt.init(project="p", argv=[])
    assert RunReader(run.dir).status().get("supervisor_pid") is None
    assert RunReader(run.dir).status().get("exit_code") is None
    resumed.finish()
    assert RunReader(run.dir).status().get("exit_code") is None


def test_under_the_launcher_the_exit_code_is_left_for_the_supervisor(store, monkeypatch):
    # A reader waits for the key to appear: the SDK must not write it, even as null.
    first = tt.init(project="p", argv=[])
    assert "exit_code" not in RunReader(first.dir).status()
    first.finish()
    monkeypatch.setenv("TT_SUPERVISED", "1")
    second = tt.init(project="p", argv=[])
    assert "exit_code" not in RunReader(second.dir).status()
    second.finish()


def test_a_stop_asked_of_a_resumed_session_under_the_launcher_is_kept(store, monkeypatch):
    run = tt.init(project="p", argv=[])
    root, stop_file = run.paths.root, run.paths.stop_file
    run.finish()
    stop_file.write_text("step", encoding="utf-8")
    monkeypatch.setenv("TT_RUN_DIR", str(root))
    monkeypatch.setenv("TT_SUPERVISED", "1")
    monkeypatch.setenv("TT_RESUME", "1")
    resumed = tt.init(project="p", argv=[])
    assert resumed.resumed is True
    # The launcher cleared any old request before this process began: this one is new.
    assert stop_file.exists()
    resumed.finish()


def test_checkpoint_metrics_given_as_scalar_objects_are_kept(tmp_path):
    class Scalar:
        """Stands in for a 0-d tensor or a NumPy scalar: not a float, but it holds one."""

        def item(self):
            return 0.25

    manager = CheckpointManager(tmp_path)
    manager.save({}, step=1, metrics={"val/loss": Scalar(), "note": "text"})
    assert manager.entries()[-1]["metrics"] == {"val/loss": 0.25}


def test_nothing_is_pruned_on_a_manifest_line_that_did_not_reach_the_disk(tmp_path, monkeypatch):
    manager = CheckpointManager(tmp_path, keep_last=1)
    manager.save({}, step=1)
    first = manager.latest()

    def refused(fd):
        raise OSError(5, "input/output error")

    monkeypatch.setattr(os, "fsync", refused)
    manager.save({}, step=2)
    assert first.exists()
    assert [entry["step"] for entry in manager.entries()] == [1, 2]


def test_a_record_after_a_broken_manifest_line_starts_on_a_line_of_its_own(tmp_path, monkeypatch):
    manager = CheckpointManager(tmp_path, keep_last=1)
    manager.save({}, step=1)
    real_open = open

    class HalfWritten:
        """A disk that fills while the line is being written."""

        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def write(self, text):
            self.handle.write(text[: len(text) // 2])
            self.handle.flush()
            raise OSError(28, "no space left on device")

    def full(path, mode="r", *args, **kwargs):
        handle = real_open(path, mode, *args, **kwargs)
        if str(path).endswith("manifest.jsonl") and "a" in mode:
            return HalfWritten(handle)
        return handle

    monkeypatch.setattr("builtins.open", full)
    manager.save({}, step=2)
    monkeypatch.undo()
    manager.save({}, step=3)
    # Whatever was removed, a fresh reader of the manifest finds a checkpoint that exists.
    again = CheckpointManager(tmp_path, keep_last=1)
    assert again.entries()[-1]["step"] == 3 and again.latest().exists()


def test_nothing_is_pruned_when_only_the_new_checkpoint_missed_the_disk(tmp_path, monkeypatch):
    from training_tracker.sdk import checkpoints

    manager = CheckpointManager(tmp_path, keep_last=1)
    manager.save({}, step=1)
    first = manager.latest()

    def not_synced(tmp, final, replace=None):
        (replace or os.replace)(tmp, final)
        return OSError(5, "input/output error")

    monkeypatch.setattr(checkpoints, "durable_replace", not_synced)
    manager.save({}, step=2)
    assert first.exists()


def test_a_directory_that_cannot_be_synced_does_not_hide_a_file_that_was_not(tmp_path, monkeypatch):
    import errno

    from training_tracker import _util

    final, tmp = tmp_path / "weights.pt", tmp_path / "weights.tmp"
    tmp.write_bytes(b"x")
    answers = iter([OSError(errno.EIO, "input/output error"), OSError(errno.EINVAL, "invalid")])

    def fsync(fd):
        raise next(answers)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(os, "open", lambda *a, **k: 0)
    monkeypatch.setattr(os, "close", lambda fd: None)
    error = _util.durable_replace(tmp, final)
    assert error.errno == errno.EIO and not _util.sync_not_offered(error)


def test_a_disk_that_offers_no_sync_still_has_its_old_checkpoints_removed(tmp_path, monkeypatch):
    import errno

    manager = CheckpointManager(tmp_path, keep_last=1)
    manager.save({}, step=1)
    first = manager.latest()

    def not_offered(fd):
        raise OSError(errno.EINVAL, "invalid argument")

    monkeypatch.setattr(os, "fsync", not_offered)
    manager.save({}, step=2)
    # Held back here, nothing would ever be removed and the disk would fill.
    assert not first.exists() and manager.latest().exists()


def test_a_record_that_cannot_be_written_as_json_licenses_nothing(tmp_path):
    from training_tracker.store.writer import JsonlWriter

    writer = JsonlWriter(tmp_path / "lines.jsonl", durable=True)
    writer.write({"fine": 1})
    assert writer.written and writer.synced
    writer.write({(1, 2): "a key json cannot hold"})
    assert not writer.written and not writer.synced
    # And a checkpoint whose metrics have such a key is recorded under the key's text.
    manager = CheckpointManager(tmp_path / "run", keep_last=1)
    manager.save({}, step=1)
    manager.save({}, step=2, metrics={(1, 2): 0.5})
    again = CheckpointManager(tmp_path / "run", keep_last=1)
    assert again.entries()[-1]["step"] == 2 and again.latest().exists()


def test_nothing_is_pruned_when_the_manifest_cannot_be_written(tmp_path, monkeypatch):
    manager = CheckpointManager(tmp_path, keep_last=1)
    manager.save({}, step=1)
    first = manager.latest()
    real_open = open

    def refuse_manifest(path, mode="r", *args, **kwargs):
        if str(path).endswith("manifest.jsonl") and "a" in mode:
            raise PermissionError(13, "read-only")
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", refuse_manifest)
    manager.save({}, step=2)
    monkeypatch.undo()
    # The manifest still names only the first checkpoint, and that file is still there.
    assert first.exists()
    # A later save that the manifest does take must not count the one it never named:
    # the first checkpoint is still the only other one a reader can find.
    assert [entry["step"] for entry in manager.entries()] == [1]
    assert [entry["step"] for entry in CheckpointManager(tmp_path).entries()] == [1]


@pytest.mark.parametrize(
    "name",
    ["../run.json", "manifest.jsonl", "a/../../status.json", "MANIFEST.JSONL", "manifest.jsonl. "],
)
def test_log_artifact_refuses_a_name_outside_artifacts(store, tmp_path, name):
    run = tt.init(project="p", argv=[])
    source = tmp_path / "plot.txt"
    source.write_text("x", encoding="utf-8")
    before = run.paths.run_json.read_bytes()
    assert run.log_artifact(source, name=name) is None
    assert run.paths.run_json.read_bytes() == before
    assert run.log_artifact(source, name="plots/plot.txt") is not None
    run.finish()


def test_failed_save_leaves_no_partial_file(tmp_path):
    manager = CheckpointManager(tmp_path)

    def broken(state, path):
        path.write_bytes(b"partial")
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError):
        manager.save({}, step=1, saver=broken)
    assert [p.name for p in tmp_path.iterdir() if p.name != "manifest.jsonl"] == []
    assert manager.latest() is None


# --- timing ----------------------------------------------------------------


def test_step_timer_separates_data_phases_and_other():
    records = []
    sync_calls = []
    timer = StepTimer(records.append, every=2, sync=lambda: sync_calls.append(1))

    def slow_loader():
        for item in range(4):
            time.sleep(0.02)  # data loading
            yield item

    for _ in timer.timed(slow_loader()):
        with timer.phase("transfer"):
            time.sleep(0.01)
        with timer.phase("compute"):
            time.sleep(0.03)
        time.sleep(0.01)  # unattributed: "other"

    assert [r["step"] for r in records] == [0, 2], "only every second step is profiled"
    first = records[0]
    assert first["warmup"] is True and first["synced"] is True
    assert first["data"] == pytest.approx(0.02, abs=0.015)
    assert first["phases"]["transfer"] == pytest.approx(0.01, abs=0.015)
    assert first["phases"]["compute"] == pytest.approx(0.03, abs=0.015)
    assert first["other"] == pytest.approx(0.01, abs=0.015)
    assert first["total"] == pytest.approx(0.07, abs=0.03)
    assert records[1]["n"] == 1 and records[1]["mean_total"] > 0.05
    assert sync_calls, "profiled phases must synchronise the device"


def test_a_profiled_step_is_not_charged_with_the_previous_steps_queued_work(monkeypatch):
    """A device that runs asynchronously: `sync` waits for the work still queued."""
    from training_tracker.sdk import timing

    clock = [0.0]
    queued = [0.0]
    monkeypatch.setattr(timing.time, "perf_counter", lambda: clock[0])

    def sync():
        clock[0] += queued[0]
        queued[0] = 0.0

    records = []
    timer = StepTimer(records.append, every=2, sync=sync)
    for _ in timer.timed(range(3)):
        with timer.phase("compute"):
            clock[0] += 0.001  # launching the kernels
            queued[0] += 0.25  # what the device still has to run
    profiled = [r for r in records if r["step"] == 2][0]
    # Step 1 is not profiled and leaves 0.25 s queued; step 2 must not inherit it.
    assert profiled["phases"]["compute"] == pytest.approx(0.251)
    assert profiled["other"] == pytest.approx(0.0)
    assert profiled["total"] == pytest.approx(0.251)


def test_step_timer_does_not_charge_time_between_epochs_to_a_step():
    records = []
    timer = StepTimer(records.append, every=1)
    for _ in timer.timed(range(2)):
        pass
    time.sleep(0.2)  # evaluation and checkpointing between epochs
    for _ in timer.timed(range(2)):
        pass
    assert [r["step"] for r in records] == [0, 1, 2, 3], "steps keep counting across epochs"
    assert all(r["total"] < 0.1 for r in records)


def test_step_timer_closes_the_step_when_the_loop_breaks():
    records = []
    timer = StepTimer(records.append, every=1)
    for item in timer.timed(range(10)):
        if item == 2:
            break
    assert [r["step"] for r in records] == [0, 1, 2]


def test_a_phase_inside_another_is_counted_once(monkeypatch):
    from training_tracker.sdk import timing

    clock = [0.0]
    monkeypatch.setattr(timing.time, "perf_counter", lambda: clock[0])
    records = []
    timer = StepTimer(records.append, every=1)
    for _ in timer.timed(range(1)):
        with timer.phase("compute"):
            clock[0] += 0.1
            with timer.phase("forward"):
                clock[0] += 0.4
            with timer.phase("backward"):
                clock[0] += 0.3
                with timer.phase("forward"):
                    clock[0] += 0.1
        clock[0] += 0.1
    (record,) = records
    assert record["total"] == pytest.approx(1.0)
    assert record["phases"] == {
        "compute": pytest.approx(0.1),
        "forward": pytest.approx(0.5),
        "backward": pytest.approx(0.3),
    }
    assert record["other"] == pytest.approx(0.1)
    assert record["data"] + sum(record["phases"].values()) + record["other"] == pytest.approx(1.0)
    # The whole of a phase that had others inside it; `backward` held a `forward`.
    assert record["inclusive"] == {
        "compute": pytest.approx(0.9),
        "backward": pytest.approx(0.4),
    }
    # A step without nesting has no such field.
    for _ in timer.timed(range(1)):
        with timer.phase("compute"):
            clock[0] += 0.1
    assert "inclusive" not in records[-1]


def test_work_left_by_unprofiled_steps_is_counted_with_them(monkeypatch):
    from training_tracker.sdk import timing

    clock = [0.0]
    queued = [0.0]
    monkeypatch.setattr(timing.time, "perf_counter", lambda: clock[0])

    def sync():
        clock[0] += queued[0]
        queued[0] = 0.0

    records = []
    timer = StepTimer(records.append, every=2, sync=sync)
    for _ in timer.timed(range(3)):
        with timer.phase("compute"):
            clock[0] += 0.001
            queued[0] += 0.25
    profiled = [r for r in records if r["step"] == 2][0]
    # Step 1 launched 0.25 s of work in 0.001 s: its time is both, not the launch alone.
    assert profiled["n"] == 1 and profiled["mean_total"] == pytest.approx(0.251)
    assert profiled["total"] == pytest.approx(0.251)


def test_a_synchronise_that_reports_failure_marks_the_timings_unsynchronised():
    records = []
    # A profiled step waits four times: before it, around its phase, and at its end.
    answers = iter([None, None, None, None, False])
    timer = StepTimer(records.append, every=1, sync=lambda: next(answers, False))
    for _ in timer.timed(range(3)):
        with timer.phase("compute"):
            pass
    assert [r["synced"] for r in records] == [True, False, False]
    assert timer.sync is None


def test_a_phase_between_steps_is_not_synchronised():
    calls = []
    timer = StepTimer(lambda record: None, every=1, sync=lambda: calls.append(1))
    for _ in timer.timed(range(2)):
        pass
    assert timer.profiling is False
    before = len(calls)
    with timer.phase("evaluation"):
        pass
    assert len(calls) == before


def test_a_torn_last_line_of_a_manifest_is_cut_off_before_a_resumed_run_writes(tmp_path):
    from training_tracker.store import gc

    manager = CheckpointManager(tmp_path, keep_last=5)
    manager.save({}, step=1)
    with open(manager.manifest_path, "ab") as handle:
        handle.write(b'{"file": "step-0000')
    resumed = CheckpointManager(tmp_path, keep_last=5)
    resumed.save({}, step=2)
    assert [entry["step"] for entry in resumed.entries()] == [1, 2]
    data = manager.manifest_path.read_bytes()
    assert b'"step-0000\n' not in data and data.endswith(b"\n")
    assert gc._lines(manager.manifest_path, whole=True) is not None

    # A last piece that is a record stays, and the next one starts on its own line.
    whole = tmp_path / "whole.jsonl"
    whole.write_bytes(b'{"a": 1}\n{"a": 2}')
    from training_tracker.store.writer import JsonlWriter

    JsonlWriter(whole, mend=True).write({"a": 3})
    lines = whole.read_bytes().splitlines()
    assert lines[:2] == [b'{"a": 1}', b'{"a": 2}'] and json.loads(lines[2]) == {"a": 3}
    assert len(lines) == 3


def test_the_machine_a_test_run_records_is_the_invented_one(store, monkeypatch):
    from conftest import INVENTED_CPU

    from training_tracker.probes import hardware

    def asked():
        raise AssertionError("a test asked the real machine what it is")

    monkeypatch.setattr(hardware, "_collect", asked)
    assert hardware.system_info()["cpu"] == INVENTED_CPU
    run = tt.init(project="p", argv=[])
    run.finish()
    assert RunReader(run.dir).provenance()["hardware"]["cpu"] == INVENTED_CPU


def test_a_starting_run_is_held_before_its_provenance_is_gathered(store, monkeypatch):
    from training_tracker.sdk import run as run_module
    from training_tracker.store import list_runs
    from training_tracker.store.reader import run_being_written

    seen = []
    real = run_module.prov.capture

    def capture(**kwargs):
        # The run can be found by now, so it must already say that a process writes it.
        (reader,) = list_runs(store)
        seen.append((reader.state(), run_being_written(reader.status())))
        return real(**kwargs)

    monkeypatch.setattr(run_module.prov, "capture", capture)
    run = tt.init(project="p", argv=[])
    assert seen == [("created", True)]
    status = RunReader(run.dir).status()
    assert status["state"] == "running" and status["started_at"] >= status["session_started_at"] - 5
    run.finish()


def test_a_start_that_is_interrupted_does_not_leave_the_run_held(store, monkeypatch):
    from training_tracker.sdk import run as run_module
    from training_tracker.store import list_runs
    from training_tracker.store.reader import run_being_written

    def interrupted(**kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(run_module.prov, "capture", interrupted)
    with pytest.raises(KeyboardInterrupt):
        tt.init(project="p", argv=[])
    (reader,) = list_runs(store)
    status = reader.status()
    assert status["state"] == "failed" and status["failure"]["type"] == "KeyboardInterrupt"
    assert reader.state() == "failed" and run_being_written(status) is False
    assert run_module._starting is None
    # The name the script calls keeps its signature and its words.
    import inspect

    assert "project" in inspect.signature(tt.init).parameters and "Create a run" in tt.init.__doc__


def test_a_directory_a_dead_process_left_is_taken_over_before_it_can_be_found(
    store, tmp_path, monkeypatch
):
    from training_tracker.sdk import run as run_module
    from training_tracker.store.reader import run_being_written

    root = store / "runs" / "20261117-100000-left"
    root.mkdir(parents=True)
    dead = {"state": "created", "pid": 2**22 + 12345, "session_started_at": 1.0}
    (root / "status.json").write_text(json.dumps(dead), encoding="utf-8")
    monkeypatch.setenv("TT_RUN_DIR", str(root))
    seen = []
    real = run_module.prov.capture

    def capture(**kwargs):
        status = json.loads((root / "status.json").read_text(encoding="utf-8"))
        seen.append((status["pid"], run_being_written(status)))
        return real(**kwargs)

    monkeypatch.setattr(run_module.prov, "capture", capture)
    run = tt.init(project="p", argv=[])
    assert seen == [(os.getpid(), True)]
    run.finish()


def _held_by_another(monkeypatch, root, **status):
    from training_tracker.store import reader

    root.mkdir(parents=True, exist_ok=True)
    held = {"state": "running", "pid": 424242, "session_started_at": 1.0, **status}
    (root / "status.json").write_text(json.dumps(held), encoding="utf-8")
    monkeypatch.setattr(reader, "run_process_alive", lambda pid, status: pid == 424242)
    monkeypatch.setenv("TT_RUN_DIR", str(root))
    return held


@pytest.mark.parametrize("resume", [True, False])
def test_a_run_another_live_process_writes_is_not_started_or_resumed(store, monkeypatch, resume):
    root = store / "runs" / "20261117-100000-held"
    held = _held_by_another(monkeypatch, root, resumes=0)
    if resume:
        (root / "run.json").write_text(json.dumps({"id": root.name, "project": "p"}))
        monkeypatch.setenv("TT_RESUME", "1")
    with pytest.raises(RuntimeError, match="being written by another process"):
        tt.init(project="p", argv=[])
    assert json.loads((root / "status.json").read_text(encoding="utf-8")) == held
    assert (root / "run.json").exists() is resume
    # Once that process has ended the run, or is gone, the same call goes through.
    from training_tracker.store import reader

    monkeypatch.setattr(reader, "run_process_alive", lambda pid, status: False)
    run = tt.init(project="p", argv=[])
    assert RunReader(run.dir).status()["pid"] == os.getpid()
    run.finish()


def test_a_resume_that_is_interrupted_lets_go_and_keeps_its_history(store, monkeypatch):
    from training_tracker.sdk import run as run_module
    from training_tracker.store.reader import run_being_written

    first = tt.init(project="p", argv=[])
    first.finish()
    started = RunReader(first.dir).status()["started_at"]
    monkeypatch.setenv("TT_RESUME_FROM", first.id)

    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(run_module.prov, "environment_info", interrupted)
    with pytest.raises(KeyboardInterrupt):
        tt.init(project="p", argv=[])
    status = RunReader(first.dir).status()
    assert status["state"] == "failed" and status["failure"]["type"] == "KeyboardInterrupt"
    assert status["started_at"] == started and status["resumes"] == 1
    assert run_being_written(status) is False
    assert run_module._active is None and run_module._starting is None
    assert run_module._starting_run is None


def test_a_start_that_fails_late_is_closed_and_not_handed_back(store, monkeypatch):
    from training_tracker.sdk import run as run_module
    from training_tracker.store import list_runs

    def refused(self):
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as patch:
        patch.setattr(run_module.Run, "_start", refused)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            tt.init(project="p", argv=[])
    (reader,) = list_runs(store)
    assert reader.state() == "failed"
    assert reader.status()["failure"]["message"] == "the run did not finish starting"
    assert run_module._active is None
    # The next start is a run of its own, not the one that never started.
    run = tt.init(project="p", argv=[])
    assert run.id != reader.id
    run.finish()


def test_the_public_init_can_be_pickled_and_keeps_its_name():
    import pickle

    assert pickle.loads(pickle.dumps(tt.init)) is tt.init
    assert tt.init.__name__ == "init" and tt.init.__qualname__ == "init"


def test_the_check_and_the_claim_of_a_start_are_one_step(store, monkeypatch, tmp_path):
    from training_tracker.sdk import run as run_module

    root = tmp_path / "elsewhere" / "run-a"  # in no store: the mark alone keeps starts apart
    monkeypatch.setenv("TT_RUN_DIR", str(root))
    seen = []
    real_refuse = run_module._refuse_if_held
    real_resolve = run_module.resolve_config

    def refuse(status, run_id):
        seen.append(("asked", (root / ".starting").exists(), status.get("pid")))
        return real_refuse(status, run_id)

    def resolve(*args, **kwargs):
        status = json.loads((root / "status.json").read_text(encoding="utf-8"))
        seen.append(("claimed", (root / ".starting").exists(), status["state"], status["pid"]))
        return real_resolve(*args, **kwargs)

    monkeypatch.setattr(run_module, "_refuse_if_held", refuse)
    monkeypatch.setattr(run_module, "resolve_config", resolve)
    run = tt.init(project="p", argv=[])
    # Asked with the mark held and nothing claimed; claimed before anything else is read.
    assert seen[0] == ("asked", True, None)
    assert seen[1] == ("claimed", False, "created", os.getpid())
    run.finish()
    # A resume claims the run as running in that same step.
    del seen[:]
    monkeypatch.setenv("TT_RESUME", "1")
    again = tt.init(project="p", argv=[])
    assert seen[1] == ("claimed", False, "running", os.getpid())
    again.finish()


def test_two_starts_in_one_directory_wait_for_each_other(tmp_path, monkeypatch):
    from training_tracker.sdk import run as run_module

    root = tmp_path / "run-a"
    root.mkdir()
    monkeypatch.setattr(run_module, "CLAIM_WAIT_S", 0.2)
    with run_module._start_claim(root):
        assert (root / ".starting").exists()
        with pytest.raises(RuntimeError, match="another process is starting"):
            with run_module._start_claim(root):
                raise AssertionError("two starts held the directory at once")
        assert (root / ".starting").exists()  # the one that waited did not take it away
    assert not (root / ".starting").exists()
    # A file left by a start that was killed holds no lock: it is taken at once, however
    # new it is, and removed afterwards.
    (root / ".starting").write_bytes(b"")
    with run_module._start_claim(root):
        pass
    assert not (root / ".starting").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows does not remove an open file")
def test_a_lock_had_on_a_file_that_was_removed_is_given_up(tmp_path, monkeypatch):
    from training_tracker.sdk import run as run_module

    root = tmp_path / "run-a"
    root.mkdir()
    real = run_module._try_lock
    taken = []

    def try_lock(fd):
        result = real(fd)
        if not taken:
            # The holder before let go just now, removing the file as it did, and a
            # third process has made the file anew.
            (root / ".starting").unlink()
            (root / ".starting").write_bytes(b"")
        taken.append(os.fstat(fd).st_ino)
        return result

    monkeypatch.setattr(run_module, "_try_lock", try_lock)
    with run_module._start_claim(root):
        assert len(taken) == 2
        assert taken[1] == os.stat(root / ".starting").st_ino != taken[0]


def test_a_file_that_cannot_be_locked_or_made_does_not_wait_for_ever(tmp_path, monkeypatch):
    from training_tracker.sdk import run as run_module

    root = tmp_path / "run-a"
    root.mkdir()
    monkeypatch.setattr(run_module, "CLAIM_WAIT_S", 0.2)
    # Held by another, for good: the wait ends at the deadline whatever the file's age.
    monkeypatch.setattr(run_module, "_try_lock", lambda fd: False)
    began = time.monotonic()
    with pytest.raises(RuntimeError, match="another process is starting"):
        with run_module._start_claim(root):
            pass
    assert time.monotonic() - began < 5
    # A file system without locks: the start goes on.
    monkeypatch.setattr(run_module, "_try_lock", lambda fd: None)
    with run_module._start_claim(root):
        pass
    assert not (root / ".starting").exists()


def test_an_interrupted_resume_hides_nothing_an_earlier_session_recorded(store, monkeypatch):
    from training_tracker.sdk import run as run_module
    from training_tracker.store.reader import drop_superseded

    first = tt.init(project="p", argv=[])
    for step in range(10):
        first.log({"loss": 1.0 / (step + 1)}, step=step)
    first.finish()
    before = RunReader(first.dir).status()
    assert len(RunReader(first.dir).scalars()) == 10
    monkeypatch.setenv("TT_RESUME_FROM", first.id)

    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(run_module.prov, "environment_info", interrupted)
    with pytest.raises(KeyboardInterrupt):
        tt.init(project="p", argv=[])
    reader = RunReader(first.dir)
    kinds = [event["type"] for event in reader.events()]
    assert kinds[-3:] == ["resume", "resume_aborted", "run_end"]
    assert len(reader.scalars()) == 10
    assert reader.status()["last_step"] == before["last_step"]
    assert reader.status()["state"] == "failed"
    # Only the resume that was withdrawn is passed over: a later one still counts.
    points = [{"step": step, "t": float(step)} for step in range(4)]
    events = [
        {"type": "resume", "t": 10.0, "from_step": 0},
        {"type": "resume_aborted", "t": 11.0},
        {"type": "resume", "t": 12.0, "from_step": 2},
    ]
    assert [p["step"] for p in drop_superseded(points, events)] == [0, 1]
    assert drop_superseded(points, events[:2]) == points
    assert drop_superseded(points, events[:1]) == []


def test_under_the_launcher_a_start_that_fails_late_is_not_handed_back(tmp_path, monkeypatch):
    from training_tracker.sdk import run as run_module

    root = tmp_path / "store" / "runs" / "20261117-100000-job"
    root.mkdir(parents=True)
    monkeypatch.setenv("TT_HOME", str(tmp_path / "store"))
    monkeypatch.setenv("TT_RUN_DIR", str(root))
    monkeypatch.setenv("TT_SUPERVISED", "1")
    theirs = {"state": "created", "supervisor_pid": 424242, "session_started_at": 1.0}
    (root / "status.json").write_text(json.dumps(theirs), encoding="utf-8")
    started = []

    def start(self):
        import threading

        # The flusher is running by the time something else cannot be started.
        started.append(self)
        self._flusher = threading.Thread(target=self._flush_loop, name="tt-flush", daemon=True)
        self._flusher.start()
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as patch:
        patch.setattr(run_module.Run, "_start", start)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            tt.init(project="p", argv=[])
    (failed,) = started
    assert run_module._active is None and failed._finished
    assert failed._flusher is not None and not failed._flusher.is_alive()
    # The status is the supervisor's to write: the SDK has not called the run failed.
    assert json.loads((root / "status.json").read_text(encoding="utf-8"))["state"] == "running"
    run = tt.init(project="p", argv=[])
    assert run is not failed
    run.finish()


def test_a_sampler_whose_thread_never_started_can_be_stopped():
    import threading

    from training_tracker.probes import Sampler

    closed = []
    sampler = Sampler(lambda record: None)
    sampler.probes = [type("Probe", (), {"close": lambda self: closed.append(1)})()]
    sampler._thread = threading.Thread(target=lambda: None)  # made, and never started
    sampler.stop()
    assert sampler._thread is None and closed == [1] and sampler.lingering is False


def test_a_file_that_cannot_be_opened_for_a_moment_is_waited_for(tmp_path, monkeypatch):
    from training_tracker.sdk import run as run_module

    root = tmp_path / "run-a"
    root.mkdir()
    real = os.open
    refusals = [PermissionError(13, "delete pending"), PermissionError(13, "delete pending")]
    locked = []

    def opening(path, *args, **kwargs):
        if str(path).endswith(".starting") and refusals:
            raise refusals.pop()
        return real(path, *args, **kwargs)

    real_lock = run_module._try_lock
    monkeypatch.setattr(run_module.os, "open", opening)
    monkeypatch.setattr(run_module, "_try_lock", lambda fd: locked.append(fd) or real_lock(fd))
    # Another start was removing the file: this one waits and then holds the lock itself.
    with run_module._start_claim(root):
        assert not refusals and len(locked) == 1
    # A file that can never be opened ends the start: it does not go on without the lock.
    monkeypatch.setattr(run_module, "CLAIM_WAIT_S", 0.2)
    refusals.extend(PermissionError(13, "read-only") for _ in range(1000))
    with pytest.raises(RuntimeError, match="cannot be written"):
        with run_module._start_claim(root):
            raise AssertionError("the start went on without the lock")


def test_a_sample_that_comes_back_after_the_run_ended_is_not_written(store):
    import threading

    release, asked = threading.Event(), threading.Event()

    class Slow:
        name = "slow"

        def available(self):
            return True

        def sample(self, pid):
            asked.set()
            release.wait(10)
            return {"proc/rss_mb": 7.0}

        def close(self):
            closed.set()

    closed = threading.Event()
    run = tt.init(project="p", argv=[])
    if run._sampler is not None:
        run._sampler.stop()
    run._telemetry_ended = False
    run._capture["telemetry"] = True
    run._telemetry_interval = 30
    run._start_sampler([Slow()])
    run._sampler.stop_wait = 0.2
    run.finish()
    assert asked.is_set() and run._sampler.lingering is True
    before = run._system._buffer[:] if hasattr(run._system, "_buffer") else None
    release.set()
    assert closed.wait(5)
    reader = RunReader(run.dir)
    assert reader.status()["state"] == "finished"
    assert not [r for r in reader.system() if r.get("m") == {"proc/rss_mb": 7.0}]
    if before is not None:
        assert run._system._buffer == before


def test_no_sample_is_taken_in_after_the_gate_is_closed_or_a_start_is_aborted(store):
    import threading

    run = tt.init(project="p", argv=[])
    if run._sampler is not None:
        run._sampler.stop()  # no sample of its own crosses the ones the test sends
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    real = run._system.append
    taken = []

    def slow(record):
        entered.set()
        release.wait()
        taken.append(record["t"])
        real(record)

    def close():
        run._end_telemetry()
        closed.set()

    run._system.append = slow
    sampling = threading.Thread(target=run._telemetry, args=({"t": 1.0, "m": {"a": 1.0}},))
    closer = threading.Thread(target=close)
    try:
        # An append that is under way finishes before the gate closes, and none follows it.
        sampling.start()
        assert entered.wait(30)
        closer.start()
        assert not closed.wait(0.3) and run._telemetry_ended is False
    finally:
        release.set()
        sampling.join(30)
        if closer.ident is not None:
            closer.join(30)
    assert closed.is_set() and run._telemetry_ended is True and taken == [1.0]
    run._telemetry({"t": 2.0, "m": {"a": 2.0}})
    assert taken == [1.0]
    run._system.append = real
    run.finish()
    assert [r["m"] for r in RunReader(run.dir).system() if r.get("m") == {"a": 1.0}]

    aborted = tt.init(project="p", argv=[])
    aborted._abort_start({"type": "RuntimeError", "message": "x"}, record=True)
    aborted._telemetry({"t": 3.0, "m": {"a": 3.0}})
    assert aborted._telemetry_ended is True and aborted._system._buffer == []
    from training_tracker.sdk import run as run_module

    run_module._active = None


def test_a_checkpoint_removed_between_two_looks_is_left_out_and_not_an_error(tmp_path, monkeypatch):
    from pathlib import Path

    from training_tracker.sdk.checkpoints import CheckpointManager

    manager = CheckpointManager(tmp_path, keep_last=5)
    manager.save({}, step=1)
    gone = manager.save({}, step=2)
    Path(gone).unlink()
    real = Path.is_file
    # As when a cleanup removes the file after it was seen and before it is measured.
    monkeypatch.setattr(Path, "is_file", lambda self: self.name == Path(gone).name or real(self))
    assert [entry["step"] for entry in CheckpointManager(tmp_path).entries()] == [1]


def test_a_claim_made_without_the_launcher_keeps_no_old_host_and_no_old_supervisor(
    store, monkeypatch
):
    from pathlib import Path

    from training_tracker import settings
    from training_tracker.sdk import run as run_module

    run = tt.init(project="p", argv=[])
    status_json = run.paths.status_json
    run.finish()
    left = json.loads(status_json.read_text(encoding="utf-8"))
    # As a run that crashed under a launcher, on a machine that has since been renamed.
    left.update(state="failed", host="another-machine", supervisor_pid=2**22 + 777)
    status_json.write_text(json.dumps(left), encoding="utf-8")
    settings.global_config_path().write_text("[capture]\nhost_details = false\n", encoding="utf-8")
    settings._forget()
    monkeypatch.setenv("TT_RUN_DIR", str(run.paths.root))
    monkeypatch.setenv("TT_RESUME", "1")
    claims = []
    real = run_module.atomic_write_json

    def write(path, value, *args, **kwargs):
        if Path(path) == status_json:
            claims.append(dict(value))
        return real(path, value, *args, **kwargs)

    monkeypatch.setattr(run_module, "atomic_write_json", write)
    resumed = tt.init(project="p", argv=[])
    assert "host" not in claims[0] and claims[0]["supervisor_pid"] is None
    assert claims[0]["pid"] == os.getpid()
    assert "host" not in RunReader(resumed.dir).status()
    resumed.finish()
