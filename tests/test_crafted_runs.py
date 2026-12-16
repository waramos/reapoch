"""Runs made of crafted files, as a bundle someone sent can be: one must not stop the rest.

Each case is a run brought in by `tt import` from a bundle the test writes, in a store that
also holds a run of this machine's own. The index (which the dashboard builds when it
starts), `tt ls` and `tt show` must go on working: the bad run is shown with what can be
read, or left out with one message, and the other run is always there.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from training_tracker._util import atomic_write_json, read_json, read_jsonl, unreadable_jsonl_tail
from training_tracker.launcher import cli
from training_tracker.paths import runs_dir
from training_tracker.server import indexer as indexer_module
from training_tracker.server.indexer import Indexer
from training_tracker.store.bundle import import_run
from training_tracker.store.compare import timing_breakdown
from training_tracker.store.reader import RunReader

GOOD = "20260102-000000-good"
CRAFTED = "20260101-000000-bad0"

# Nested deeper than the JSON parser's stack allows.
DEEP = "[" * 100_000 + "]" * 100_000

# One profiled step of session 0, as the SDK records it.
STEP = {
    "step": 1,
    "t": 1.0,
    "total": 0.2,
    "data": 0.05,
    "phases": {"compute": 0.1},
    "other": 0.05,
    "synced": True,
    "session": 0,
}

CASES: dict[str, dict[str, Any]] = {
    "backend_sessions_object": {"provenance.json": {"backend_sessions": {"x": {}}}},
    "backend_session_number": {"provenance.json": {"backend_sessions": [1]}},
    "backend_history_number": {"provenance.json": {"backend_history": 5}},
    "hardware_text": {"provenance.json": {"hardware": "x"}},
    "environment_text": {"provenance.json": {"environment": "x"}},
    "code_text": {"provenance.json": {"code": "x"}},
    "tags_number": {"run.json": {"tags": 5}},
    "started_at_text": {"status.json": {"started_at": "a"}},
    "finished_started_at_text": {
        "status.json": {"state": "finished", "started_at": "a", "ended_at": 5.0}
    },
    "state_list": {"status.json": {"state": ["finished"]}},
    "peaks_list": {"status.json": {"peaks": [1]}},
    "cpu_peaks_list": {
        "status.json": {"peaks": [1]},
        "provenance.json": {"backend": {"backend": "cpu"}},
    },
    "annotations_of_other_types": {"annotations.jsonl": '{"archived": "false"}\n{"add_tags": 5}\n'},
    "config_deep": {"config.json": DEEP},
    "records_deep": {
        "events.jsonl": DEEP + "\n",
        "metrics/scalars.jsonl": DEEP + '\n{"step": 1, "t": 1.0, "m": {"loss": 0.5}}\n',
    },
    "timed_sessions_object": {
        "provenance.json": {"backend_sessions": {"x": {}}},
        "metrics/timing.jsonl": json.dumps(STEP) + "\n",
    },
    "timing_of_other_types": {
        "metrics/timing.jsonl": json.dumps(
            {**STEP, "t": "x", "total": "x", "phases": [1], "inclusive": "x", "session": [0]}
        )
        + "\n"
    },
    "checkpoint_step_text": {
        "checkpoints/manifest.jsonl": (
            '{"file":"step-x.pt","step":"x","t":1.0}\n{"file":"step-1.pt","step":1,"t":2.0}\n'
        )
    },
}


def _bundle(path: Path, files: dict[str, Any]) -> Path:
    meta = {"id": CRAFTED, "name": "crafted", "project": "survey", "created": 1.0}
    meta.update(files.get("run.json", {}))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("run/run.json", json.dumps(meta))
        for name, content in files.items():
            if name != "run.json":
                text = content if isinstance(content, str) else json.dumps(content)
                archive.writestr(f"run/{name}", text)
    return path


def _two_runs(store: Path, tmp_path: Path, files: dict[str, Any]) -> None:
    """This machine's run, and one imported from a bundle that holds `files`."""
    root = runs_dir(store) / GOOD
    atomic_write_json(
        root / "run.json", {"id": GOOD, "name": "good", "project": "survey", "created": 2.0}
    )
    atomic_write_json(
        root / "status.json", {"state": "finished", "started_at": 10.0, "ended_at": 70.0}
    )
    import_run(_bundle(tmp_path / "crafted.zip", files), store)


def _poll(store: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """What the dashboard's start-up does: one full poll. Returns its messages and rows."""
    index = Indexer(store)
    try:
        messages = index.poll(True)
        rows, _ = index.rows()
    finally:
        index.close()
    return messages, {row["id"]: row for row in rows}


@pytest.mark.parametrize("case", [c for c in CASES if c != "checkpoint_step_text"])
def test_the_index_holds_both_runs(store, tmp_path, case):
    _two_runs(store, tmp_path, CASES[case])
    messages, rows = _poll(store)
    assert [m for m in messages if m["type"] == "error"] == []
    assert sorted(rows) == [CRAFTED, GOOD]


@pytest.mark.parametrize(
    "case",
    [
        "backend_sessions_object",
        "backend_session_number",
        "backend_history_number",
        "hardware_text",
        "environment_text",
        "code_text",
        "tags_number",
        "started_at_text",
        "finished_started_at_text",
        "peaks_list",
        "cpu_peaks_list",
        "annotations_of_other_types",
        "records_deep",
    ],
)
@pytest.mark.parametrize("as_json", [False, True])
def test_ls_lists_both_runs(store, tmp_path, capsys, case, as_json):
    _two_runs(store, tmp_path, CASES[case])
    assert cli.main(["ls", "--json"] if as_json else ["ls"]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    if as_json:
        assert [row["id"] for row in json.loads(out)] == [GOOD, CRAFTED]
    else:
        assert GOOD in out and CRAFTED in out


@pytest.mark.parametrize(
    "case",
    [
        "backend_sessions_object",
        "backend_session_number",
        "backend_history_number",
        "hardware_text",
        "environment_text",
        "code_text",
        "tags_number",
        "started_at_text",
        "finished_started_at_text",
        "peaks_list",
        "cpu_peaks_list",
        "annotations_of_other_types",
        "config_deep",
        "records_deep",
        "timed_sessions_object",
        "timing_of_other_types",
        "checkpoint_step_text",
    ],
)
@pytest.mark.parametrize("as_json", [False, True])
def test_show_reads_what_it_can(store, tmp_path, capsys, case, as_json):
    _two_runs(store, tmp_path, CASES[case])
    assert cli.main(["show", CRAFTED, *(["--json"] if as_json else [])]) == 0
    out, err = capsys.readouterr()
    assert CRAFTED in out
    assert "unexpected error" not in err
    assert not (store / "crashes").exists()


def test_what_cannot_be_read_is_shown_as_not_recorded(store, tmp_path):
    status = {"state": "finished", "started_at": "a", "ended_at": 5.0, "peaks": [1]}
    provenance = {"hardware": "x", "backend_sessions": [{"backend": {"backend": "cpu"}}, 1]}
    _two_runs(store, tmp_path, {"status.json": status, "provenance.json": provenance})
    _, rows = _poll(store)
    row = rows[CRAFTED]
    assert (row["started_at"], row["ended_at"], row["duration_s"]) == (None, 5.0, None)
    # The latest session cannot be read, so it registered no backend: an earlier
    # session's does not stand in for it.
    assert (row["backend"], row["backend_status"]) == (None, "unverified")
    assert row["gpu"] is None
    assert row["peaks"] == {}
    assert rows[GOOD]["duration_s"] == 60.0


def test_a_state_that_is_not_text_is_unknown(store, tmp_path, capsys):
    _two_runs(store, tmp_path, CASES["state_list"])
    assert RunReader(runs_dir(store) / CRAFTED).state() == "unknown"
    _, rows = _poll(store)
    assert rows[CRAFTED]["state"] == "unknown"
    assert cli.main(["ls"]) == 0
    line = next(line for line in capsys.readouterr().out.splitlines() if CRAFTED in line)
    assert "unknown" in line.split() and "finished" not in line


def test_checkpoints_whose_step_or_time_is_not_a_number_are_left_out(store, tmp_path):
    """The run page reads this list; one entry it cannot place must not make it fail."""
    entries = [
        {"file": "step-2.pt", "step": 2, "t": 3.0},
        {"file": "step-x.pt", "step": "x", "t": 1.0},
        {"file": "step-1.pt", "step": 1, "t": 2.0},
        {"file": "later.pt", "step": 1, "t": "later"},
    ]
    manifest = "".join(json.dumps(entry) + "\n" for entry in entries)
    _two_runs(store, tmp_path, {"checkpoints/manifest.jsonl": manifest})
    reader = RunReader(runs_dir(store) / CRAFTED)
    assert [entry["file"] for entry in reader.checkpoints()] == ["step-1.pt", "step-2.pt"]


def test_json_nested_too_deep_to_parse_is_unreadable(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(DEEP, encoding="utf-8")
    assert read_json(path, {}) == {}


@pytest.mark.parametrize(
    "error", [KeyError(-1), IndexError("list index out of range")], ids=["KeyError", "IndexError"]
)
def test_the_index_reports_a_run_that_raises_a_lookup_error(store, tmp_path, monkeypatch, error):
    _two_runs(store, tmp_path, {})
    summarize = indexer_module.summarize

    def failing(reader):
        if reader.id == CRAFTED:
            raise error
        return summarize(reader)

    monkeypatch.setattr(indexer_module, "summarize", failing)
    messages, rows = _poll(store)
    errors = [m for m in messages if m["type"] == "error"]
    assert [(m["run"], m["error"]) for m in errors] == [(CRAFTED, repr(error))]
    assert sorted(rows) == [GOOD]


def test_a_record_nested_too_deep_is_skipped_as_any_line_that_does_not_parse(store, tmp_path):
    """The run's other records are read: by the index, the run page and `tt metrics` alike."""
    _two_runs(store, tmp_path, CASES["records_deep"])
    messages, rows = _poll(store)
    assert [m for m in messages if m["type"] == "error"] == []
    assert rows[CRAFTED]["metrics"]["loss"]["last"] == 0.5
    reader = RunReader(runs_dir(store) / CRAFTED)
    assert [event["type"] for event in reader.events()] == ["imported"]
    assert reader.summary()["loss"]["last"] == 0.5


def test_a_last_line_nested_too_deep_is_a_tail_that_cannot_be_read(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_bytes(('{"type": "run_start"}\n' + DEEP + "\n").encode("utf-8"))
    assert read_jsonl(path) == [{"type": "run_start"}]
    assert unreadable_jsonl_tail(path) == len(DEEP) + 1
    # What the index reads again of a run's points after a resume.
    assert indexer_module._records_before(path, path.stat().st_size) == [{"type": "run_start"}]


def test_a_run_that_still_cannot_be_read_is_left_out(store, tmp_path, capsys, monkeypatch):
    """A run whose files raise while they are read stops that run alone."""
    _two_runs(store, tmp_path, {})
    summarize = cli.summarize

    def failing(reader):
        if reader.id == CRAFTED:
            raise RecursionError("maximum recursion depth exceeded")
        return summarize(reader)

    monkeypatch.setattr(indexer_module, "summarize", failing)
    monkeypatch.setattr(cli, "summarize", failing)
    messages, rows = _poll(store)
    errors = [m for m in messages if m["type"] == "error"]
    assert [m["run"] for m in errors] == [CRAFTED]
    assert "RecursionError" in errors[0]["error"]
    assert sorted(rows) == [GOOD]

    assert cli.main(["ls"]) == 0
    out, err = capsys.readouterr()
    assert GOOD in out and CRAFTED not in out
    assert len(err.splitlines()) == 1
    assert CRAFTED in err and "RecursionError" in err

    assert cli.main(["ls", "--json"]) == 0
    out, err = capsys.readouterr()
    assert [row["id"] for row in json.loads(out)] == [GOOD]
    assert len(err.splitlines()) == 1 and CRAFTED in err
    assert not (store / "crashes").exists()


@pytest.mark.parametrize(
    "provenance",
    [
        {"backend_sessions": {"x": {}}},
        {"backend_sessions": [1]},
        {"backend_sessions": [{"backend": {"backend": "cpu"}}]},
        {"backend_sessions": [{"session": [0], "backend": "cpu"}]},
        {"backend_history": 5},
        {"backend_history": [1, {"backend": "cpu", "until": "x"}]},
    ],
    ids=["object", "number", "unnumbered", "list_number", "history_number", "history_entries"],
)
def test_timing_reads_its_records_beside_sessions_of_the_wrong_shape(store, tmp_path, provenance):
    """No session it can read claims the step, so it counts as a step from before sessions."""
    files = {"provenance.json": provenance, "metrics/timing.jsonl": json.dumps(STEP) + "\n"}
    _two_runs(store, tmp_path, files)
    timing = timing_breakdown(RunReader(runs_dir(store) / CRAFTED))
    assert (timing["profiled_steps"], timing["total"]) == (1, 0.2)
    assert [segment["sessions"] for segment in timing["segments"]] == [[0]]


def test_timing_figures_of_the_wrong_type_are_not_recorded(store, tmp_path):
    good = {**STEP, "total": 0.4, "n": 2, "mean_total": 0.3}
    bad = {**STEP, "t": "x", "total": "x", "data": None, "phases": [1], "other": {}, "n": "2"}
    partly = {**STEP, "phases": {"compute": "x", "loss": 0.1}, "inclusive": {"compute": [1]}}
    partly.update(n=10**400, mean_total=1.0, session=[0])
    records = "".join(json.dumps(record) + "\n" for record in (good, bad, partly))
    _two_runs(store, tmp_path, {"metrics/timing.jsonl": records})
    timing = timing_breakdown(RunReader(runs_dir(store) / CRAFTED))
    assert timing["profiled_steps"] == 3
    assert timing["total"] == pytest.approx((0.4 + 0.2) / 3)
    assert timing["data"] == pytest.approx((0.05 + 0.05) / 3)
    assert timing["phases"] == pytest.approx({"compute": 0.1 / 3, "loss": 0.1 / 3})
    assert timing["outside_compute"] == pytest.approx(1 - 0.1 / 0.6)
    # Only the good record's count of plain steps is a whole number a float can hold.
    assert (timing["unprofiled_steps"], timing["step_time_unprofiled"]) == (2, 0.3)
    assert [segment["sessions"] for segment in timing["segments"]] == [[0]]


def test_annotations_read_only_what_tt_tag_and_the_server_write(store, tmp_path):
    """A bundle's or a hand-edited file cannot archive a run with "false" or tag it with 1."""
    edits = [
        {"tags": ["kept", 1]},
        {"add_tags": ["added", None], "remove_tags": "kept"},
        {"add_tags": "xyz"},
        {"archived": "false", "note": 5},
        {"archived": 1},
    ]
    annotations = "".join(json.dumps(edit) + "\n" for edit in edits)
    _two_runs(store, tmp_path, {"annotations.jsonl": annotations})
    found = RunReader(runs_dir(store) / CRAFTED).annotations()
    # `imported` is the tag `tt import` adds.
    assert found == {"tags": ["kept", "added", "imported"], "note": "", "archived": False}
