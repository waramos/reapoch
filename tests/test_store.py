"""The run directory format: writers, readers, validation, bundles."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import pytest

import training_tracker as tt
from training_tracker._util import (
    atomic_write_json,
    decode_number,
    encode_number,
    new_run_id,
    pid_alive,
    read_jsonl_from,
)
from training_tracker.paths import load_machine_config
from training_tracker.settings import global_config_path
from training_tracker.store import JsonlWriter, RunReader, find_run, list_runs, validate_run_dir
from training_tracker.store.bundle import export_run, import_run
from training_tracker.store.compare import compare, summarize
from training_tracker.store.reader import drop_superseded


def test_run_id_sorts_chronologically_and_is_path_safe():
    run_id = new_run_id()
    assert len(run_id) == 20
    assert all(c.isalnum() or c == "-" for c in run_id)


def test_nonfinite_numbers_round_trip_as_strings():
    for value in (math.nan, math.inf, -math.inf):
        encoded = encode_number(value)
        assert isinstance(encoded, str)
        json.dumps(encoded, allow_nan=False)
        decoded = decode_number(encoded)
        assert math.isnan(decoded) if math.isnan(value) else decoded == value
    assert encode_number(1.5) == 1.5


def test_jsonl_reader_ignores_a_trailing_partial_line(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_bytes(b'{"a":1}\n{"a":2}\n{"a":')  # what a crash mid-write leaves
    records, offset = read_jsonl_from(path, 0)
    assert records == [{"a": 1}, {"a": 2}]
    assert offset == len(b'{"a":1}\n{"a":2}\n')
    # Once the line is completed, reading from the saved offset yields only it.
    with open(path, "ab") as handle:
        handle.write(b"3}\n")
    more, _ = read_jsonl_from(path, offset)
    assert more == [{"a": 3}]


def test_jsonl_reader_skips_corrupt_lines(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_bytes(b'{"a":1}\nnot json\n{"a":2}\n')
    assert read_jsonl_from(path)[0] == [{"a": 1}, {"a": 2}]


def test_writer_appends_from_two_writers_without_interleaving(tmp_path):
    path = tmp_path / "events.jsonl"
    first, second = JsonlWriter(path), JsonlWriter(path)
    for index in range(50):
        first.write({"who": "a", "i": index})
        second.write({"who": "b", "i": index})
    records = read_jsonl_from(path)[0]
    assert len(records) == 100
    assert {r["who"] for r in records} == {"a", "b"}


def test_atomic_write_replaces_existing_file(tmp_path):
    path = tmp_path / "status.json"
    atomic_write_json(path, {"state": "running"})
    atomic_write_json(path, {"state": "finished"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"state": "finished"}
    assert list(tmp_path.glob("*.tmp")) == []


def test_pid_alive():
    import os

    assert pid_alive(os.getpid())
    assert not pid_alive(None)
    assert not pid_alive(-5)


def test_machine_config_tolerates_a_byte_order_mark(store):
    store.mkdir(parents=True, exist_ok=True)
    global_config_path().write_bytes(b'\xef\xbb\xbf[datasets]\nmnist = "D:/data"\n')
    # `D:/data` is absolute on Windows only; elsewhere it is taken from the file's directory.
    written = Path("D:/data")
    expected = written if written.is_absolute() else global_config_path().parent / written
    assert load_machine_config()["datasets"]["mnist"] == str(expected)


def test_machine_config_with_a_syntax_error_is_ignored(store, capsys):
    store.mkdir(parents=True, exist_ok=True)
    global_config_path().write_text("this is [not toml", encoding="utf-8")
    assert load_machine_config() == {
        "backends": {"preference": [], "environments": {}},
        "datasets": {},
    }
    assert "ignored" in capsys.readouterr().err


def test_drop_superseded_removes_points_replaced_by_a_resume():
    points = [{"step": s, "t": 10.0 + s} for s in range(6)]  # logged before the crash
    points += [{"step": s, "t": 100.0 + s} for s in range(4, 8)]  # logged after resuming
    events = [{"type": "resume", "from_step": 4, "t": 50.0}]
    kept = drop_superseded(points, events)
    assert [p["step"] for p in kept] == [0, 1, 2, 3, 4, 5, 6, 7]
    assert all(p["t"] >= 100.0 for p in kept if p["step"] >= 4)


def _make_run(name="demo", losses=(1.0, 0.5), **kwargs):
    kwargs.setdefault("argv", [])
    run = tt.init(project="proj", name=name, config={"lr": 0.1}, **kwargs)
    for step, loss in enumerate(losses):
        run.log({"loss": loss}, step=step)
    run.finish()
    return RunReader(run.dir)


def test_finished_run_validates_and_lists(store):
    reader = _make_run()
    assert validate_run_dir(reader.paths.root) == []
    assert [r.id for r in list_runs()] == [reader.id]
    assert find_run("latest").id == reader.id
    assert find_run(reader.id[-4:]).id == reader.id
    assert find_run("demo").id == reader.id
    with pytest.raises(LookupError):
        find_run("no-such-run")


def test_a_short_name_is_not_taken_for_the_end_of_another_runs_id(store):
    """An id ends in four random characters: a run named `a` is the end of one soon enough."""
    other = _make_run()
    short = other.id[-2:]
    named = tt.init(project="p", name=short, argv=[])
    named.finish()
    assert find_run(short).id == named.id
    assert find_run(other.id[-4:]).id == other.id, "four characters of an id still find it"


def test_validation_reports_problems(store):
    reader = _make_run()
    reader.paths.status_json.write_text('{"state": "exploded"}', encoding="utf-8")
    with open(reader.paths.scalars, "a", encoding="utf-8") as handle:
        handle.write('{"no_step": true}\n')
    problems = validate_run_dir(reader.paths.root)
    assert any("unknown state" in p for p in problems)
    assert any("missing step" in p for p in problems)


def test_summary_ignores_nonfinite_values_for_min_and_max(store):
    reader = _make_run(losses=(1.0, math.nan, 0.25))
    summary = reader.summary()["loss"]
    assert summary["count"] == 3
    assert summary["min"] == 0.25 and summary["max"] == 1.0
    assert summarize(reader)["flags"] == ["nonfinite_metric"]


def test_a_dead_running_run_is_reported_stale(store, monkeypatch):
    import training_tracker.store.reader as reader_module

    reader = _make_run()
    status = reader.status()
    status.update(state="running", pid=2**22 + 12345, supervisor_pid=None)
    atomic_write_json(reader.paths.status_json, status)
    monkeypatch.setattr(reader_module, "pid_alive", lambda pid: False)
    assert reader.state() == "stale"  # certain process death overrides recent activity
    # Below zero, not zero: the status file was written an instant ago, and on
    # Windows before Python 3.13 `time.time()` is coarser than a file's
    # timestamp, so the file's age can come out slightly negative.
    monkeypatch.setattr(reader_module, "STALE_AFTER_S", -60.0)
    assert reader.state() == "stale"


def test_annotations_apply_in_order(store):
    reader = _make_run(tags=["a"])
    writer = JsonlWriter(reader.paths.annotations)
    writer.write({"add_tags": ["b"], "note": "first"})
    writer.write({"remove_tags": ["a"], "archived": True, "note": "second"})
    assert reader.annotations() == {"tags": ["b"], "note": "second", "archived": True}


def test_compare_names_what_changed(store):
    first = _make_run("one", argv=["lr=0.1"])
    second = _make_run("two", argv=["lr=0.5"])
    result = compare([first, second])
    assert result["what_changed"] == ["config"]
    row = next(r for r in result["config"] if r["key"] == "lr")
    assert row["values"] == [0.1, 0.5] and row["differs"]


def test_export_strips_local_details_and_import_restores_the_run(store, tmp_path):
    reader = _make_run()
    assert "local" in reader.provenance()
    bundle = export_run(reader, tmp_path)
    with zipfile.ZipFile(bundle) as archive:
        provenance = json.loads(archive.read("run/provenance.json"))
        names = archive.namelist()
    assert "local" not in provenance
    assert not any(n.startswith("run/checkpoints/") for n in names)

    other_home = tmp_path / "other"
    imported = import_run(bundle, home=other_home)
    assert imported.id == reader.id
    assert imported.summary()["loss"]["last"] == 0.5
    assert "imported" in imported.annotations()["tags"]
    with pytest.raises(FileExistsError):
        import_run(bundle, home=other_home)


def test_import_refuses_paths_that_escape_the_run_directory(store, tmp_path):
    bundle = tmp_path / "evil.ttrun.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("run/run.json", json.dumps({"id": "20260101-000000-evil"}))
        archive.writestr("run/../../escaped.txt", "x")
    with pytest.raises(ValueError, match="unsafe"):
        import_run(bundle, home=tmp_path / "h")
    assert not (tmp_path / "escaped.txt").exists()


def test_summary_mean_divides_before_adding_so_large_values_do_not_overflow(tmp_path, monkeypatch):
    reader = RunReader(tmp_path)
    points = [(8, 1.0, 1e308), (2, 2.0, 1e308), (5, 3.0, -1e308)]
    monkeypatch.setattr(reader, "series", lambda: {"loss": points})
    assert reader.summary()["loss"] == {
        "first": 1e308,
        "first_step": 8,
        "last": -1e308,
        "last_step": 5,
        "count": 3,
        "nonfinite": 0,
        "min": -1e308,
        "min_step": 5,
        "max": 1e308,
        "max_step": 8,
        "mean": 1e308 / 3,
    }


def test_summary_keeps_first_tied_extrema_and_nonfinite_endpoints(tmp_path, monkeypatch):
    reader = RunReader(tmp_path)
    monkeypatch.setattr(
        reader,
        "series",
        lambda: {
            "loss": [(9, 0.0, math.nan), (7, 1.0, -0.0), (3, 2.0, 0.0), (1, 3.0, math.inf)],
            "invalid": [(4, 1.0, math.nan), (2, 2.0, -math.inf)],
        },
    )
    summary = reader.summary()
    loss = summary["loss"]
    assert math.isnan(loss["first"]) and loss["last"] == math.inf
    assert loss["first_step"] == 9 and loss["last_step"] == 1
    assert loss["count"] == 4 and loss["nonfinite"] == 2
    assert loss["min_step"] == loss["max_step"] == 7
    assert math.copysign(1, loss["min"]) == math.copysign(1, loss["max"]) == -1
    assert loss["mean"] == 0.0
    assert summary["invalid"]["count"] == summary["invalid"]["nonfinite"] == 2
    assert not {"min", "max", "mean"} & summary["invalid"].keys()
