"""Runs made of crafted files, as a bundle someone sent can be: one must not stop the rest.

Each case is a run brought in by `tt import` from a bundle the test writes, in a store that
also holds a run of this machine's own. The index (which the dashboard builds when it
starts), `tt ls`, `tt show` and `tt compare` must go on working: the bad run is shown with
what can be read, or left out with one message, and the other run is always there.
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
from training_tracker.store.analysis import list_results
from training_tracker.store.bundle import import_run
from training_tracker.store.compare import compare, timing_breakdown
from training_tracker.store.lineage import lineage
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

# A whole number too large for a float: JSON holds it, and `float()` of it raises.
HUGE = 10**400


def _lines(*records: Any) -> str:
    """A JSON lines file of these records; a record given as text is written as it is."""
    return "".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in records)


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
    "capabilities_text": {"provenance.json": {"backend": {"backend": "cuda", "capabilities": "x"}}},
    "project_list": {"run.json": {"project": ["survey"]}},
    "name_too_large": {"run.json": {"name": HUGE}},
    "datasets_text": {"provenance.json": {"datasets": "x"}},
    "dataset_text": {"provenance.json": {"datasets": {"digits": "x"}}},
    "selection_text": {"provenance.json": {"data_selection": "x"}},
    "selection_number": {"provenance.json": {"data_selection": 5}},
    "resume_events_of_other_types": {
        "events.jsonl": _lines(
            {"type": "config_changed_on_resume", "changes": 5},
            {"type": "config_changed_on_resume", "changes": [1]},
            {"type": "nonfinite_metric", "key": [1], "step": 1},
        )
    },
    "grid_region_number": {"grid.json": {"schema_version": 2, "settings": {"region": 7}}},
    "grid_country_number": {"grid.json": {"schema_version": 2, "settings": {"country": 7}}},
    "grid_country_list_beside_region": {
        "grid.json": {"schema_version": 2, "settings": {"region": "ARG", "country": [7]}}
    },
    "metric_too_large": {
        "metrics/scalars.jsonl": _lines({"step": 1, "t": 1.0, "m": {"loss": HUGE}})
    },
    "session_end_too_large": {
        "events.jsonl": _lines({"type": "run_start", "t": 1.0}, {"type": "run_end", "t": HUGE})
    },
    "session_end_infinite": {
        "events.jsonl": _lines({"type": "run_start", "t": 1.0}, '{"type": "run_end", "t": 1e309}')
    },
    "sample_time_too_large": {
        "metrics/system.jsonl": _lines({"t": HUGE, "m": {"gpu/power_w": 100.0}})
    },
    "power_too_large": {"metrics/system.jsonl": _lines({"t": 1.0, "m": {"gpu/power_w": HUGE}})},
    "started_at_too_large": {
        "status.json": {"state": "finished", "started_at": HUGE, "ended_at": 5.0}
    },
    "failure_text": {"status.json": {"state": "failed", "failure": "x"}},
    # Each time is a float; the time between them is not.
    "duration_infinite": {
        "status.json": {"state": "finished", "started_at": -1e308, "ended_at": 1e308}
    },
    "commit_number": {"provenance.json": {"code": {"commit": 7}}},
    "peaks_too_large": {"status.json": {"peaks": {"cpu/util": HUGE, "gpu/power_w": HUGE}}},
    "preflight_of_other_types": {
        "events.jsonl": _lines(
            {"type": ["preflight"]},
            {"type": "preflight", "report": "x"},
            {"type": "preflight", "report": {"resources": {"gpu": "x"}}},
            {"type": "preflight_refused", "resources": 5},
            {
                "type": "preflight_comparison",
                "estimated_allocator_bytes": "x",
                "measured_peak_bytes": HUGE,
                "allocator_measured_to_estimated_ratio": [1],
                "card": "x",
            },
        )
    },
    "artifact_kinds_of_other_types": {
        "artifacts/manifest.jsonl": _lines({"file": "a.txt", "kind": [1]}, {"file": "b.txt"})
    },
    "checkpoint_size_too_large": {
        "checkpoints/manifest.jsonl": _lines(
            {"file": "step-1.pt", "step": 1, "t": 1.0, "size": HUGE}
        )
    },
    "peaks_of_other_types": {"status.json": {"peaks": {"cpu/util": "x", "proc/rss_mb": HUGE}}},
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
        "capabilities_text",
        "metric_too_large",
        "session_end_too_large",
        "session_end_infinite",
        "duration_infinite",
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
        "capabilities_text",
        "grid_region_number",
        "grid_country_number",
        "grid_country_list_beside_region",
        "metric_too_large",
        "session_end_too_large",
        "sample_time_too_large",
        "power_too_large",
        "started_at_too_large",
        "failure_text",
        "duration_infinite",
        "commit_number",
        "peaks_too_large",
        "preflight_of_other_types",
        "artifact_kinds_of_other_types",
        "checkpoint_size_too_large",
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


@pytest.mark.parametrize(
    "case",
    [
        "capabilities_text",
        "code_text",
        "hardware_text",
        "environment_text",
        "datasets_text",
        "dataset_text",
        "selection_text",
        "selection_number",
        "resume_events_of_other_types",
        "grid_region_number",
        "grid_country_number",
        "grid_country_list_beside_region",
        "metric_too_large",
        "session_end_too_large",
        "sample_time_too_large",
        "power_too_large",
        "started_at_too_large",
    ],
)
@pytest.mark.parametrize("as_json", [False, True])
def test_compare_reads_what_it_can(store, tmp_path, capsys, case, as_json):
    _two_runs(store, tmp_path, CASES[case])
    assert cli.main(["compare", GOOD, CRAFTED, *(["--json"] if as_json else [])]) == 0
    out, err = capsys.readouterr()
    assert CRAFTED[-9:] in out  # the text shows the end of each id
    assert "unexpected error" not in err
    assert not (store / "crashes").exists()


def test_section_values_that_are_not_objects_are_compared_as_not_recorded(store, tmp_path):
    files = {"provenance.json": {"code": "x", "datasets": {"digits": "x"}, "hardware": [1]}}
    _two_runs(store, tmp_path, files)
    result = compare([RunReader(runs_dir(store) / name) for name in (GOOD, CRAFTED)])
    rows = {row["key"]: row["values"] for row in result["provenance"]["code"]}
    assert rows["commit"] == [None, None]
    data = {row["key"]: row["values"] for row in result["provenance"]["data"]}
    assert data["digits.present"] == [False, True]
    assert data["digits.sha256"] == [None, None]
    hardware = {row["key"]: row["values"] for row in result["provenance"]["hardware"]}
    assert hardware["gpu"] == [None, None]


@pytest.mark.parametrize("case", ["capabilities_text", "peaks_of_other_types"])
def test_report_reads_what_it_can(store, tmp_path, capsys, case):
    _two_runs(store, tmp_path, CASES[case])
    assert cli.main(["report", GOOD, CRAFTED, "-o", str(tmp_path / "report")]) == 0
    _, err = capsys.readouterr()
    assert "unexpected error" not in err
    assert not (store / "crashes").exists()


def test_a_peak_that_is_not_a_number_is_reported_as_not_recorded(store, tmp_path, capsys):
    _two_runs(store, tmp_path, CASES["peaks_of_other_types"])
    assert cli.main(["report", CRAFTED, "-o", str(tmp_path / "report")]) == 0
    _, md_path = capsys.readouterr().out.split()
    lines = Path(md_path).read_text(encoding="utf-8").splitlines()
    assert "| cpu/util | % | — |" in lines
    assert "| proc/rss_mb | MB | — |" in lines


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


def _analyses(*entries: dict[str, Any]) -> dict[str, Any]:
    """An analysis manifest of these entries, and a result file for each name."""
    files: dict[str, Any] = {"analysis/manifest.jsonl": _lines(*entries)}
    for entry in entries:
        files[f"analysis/{entry['name']}.json"] = {"schema": 1, "kind": "units", "data": {}}
    return files


def test_an_analysis_created_at_a_time_too_large_for_a_float_sorts_first(store, tmp_path, capsys):
    entries = (
        {"name": "units-1", "kind": "units", "created": 5.0},
        {"name": "units-2", "kind": "units", "created": HUGE},
    )
    _two_runs(store, tmp_path, _analyses(*entries))
    names = [entry["name"] for entry in list_results(runs_dir(store) / CRAFTED)]
    assert names == ["units-2", "units-1"]
    assert cli.main(["analyses", CRAFTED]) == 0
    out, err = capsys.readouterr()
    assert "units-1" in out and "units-2" in out
    assert "unexpected error" not in err


def test_an_analysis_whose_kind_is_not_text_is_left_out(store, tmp_path, capsys):
    """Every reader selects and shows a result by its kind: `tt analyses`, `tt trace`, the page."""
    entries = (
        {"name": "units-1", "kind": "units", "created": 1.0},
        {"name": "units-2", "created": 2.0},
        {"name": "units-3", "kind": [1], "created": 3.0},
    )
    _two_runs(store, tmp_path, _analyses(*entries))
    assert [entry["name"] for entry in list_results(runs_dir(store) / CRAFTED)] == ["units-1"]
    assert cli.main(["analyses", CRAFTED]) == 0
    out, err = capsys.readouterr()
    assert "units-1" in out and "units-2" not in out and "units-3" not in out
    assert "unexpected error" not in err


@pytest.mark.parametrize("datasets", [{"digits": "x"}, "x"], ids=["entry_text", "section_text"])
def test_lineage_reads_what_it_can_of_records_and_sections_of_other_types(
    store, tmp_path, datasets
):
    """The run page asks for the lineage of the run, which also looks through every other run."""
    provenance = {"backend": "x", "code": "x", "environment": "x", "datasets": datasets}
    declared = _lines(
        "5", {"type": "model", "name": ["m"]}, {"type": "model", "name": "m", "version": [1]}
    )
    _two_runs(store, tmp_path, {"provenance.json": provenance, "lineage.jsonl": declared})
    found = lineage(RunReader(runs_dir(store) / CRAFTED), store)
    assert (found["run"]["backend"], found["run"]["commit"]) == (None, None)
    assert found["inputs"]["datasets"] == ([{"alias": "digits"}] if datasets != "x" else [])
    assert (found["inputs"]["code"], found["inputs"]["environment"]) == ({}, {})
    assert [(p["name"], p["version"]) for p in found["parents"]] == [(["m"], None), ("m", [1])]
    assert lineage(RunReader(runs_dir(store) / GOOD), store)["children"] == []
