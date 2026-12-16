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

from training_tracker._util import atomic_write_json, read_json
from training_tracker.launcher import cli
from training_tracker.paths import runs_dir
from training_tracker.server import indexer as indexer_module
from training_tracker.server.indexer import Indexer
from training_tracker.store.bundle import import_run
from training_tracker.store.reader import RunReader

GOOD = "20260102-000000-good"
CRAFTED = "20260101-000000-bad0"

# Nested deeper than the JSON parser's stack allows.
DEEP = "[" * 100_000 + "]" * 100_000

CASES: dict[str, dict[str, Any]] = {
    "backend_sessions_object": {"provenance.json": {"backend_sessions": {"x": {}}}},
    "backend_session_number": {"provenance.json": {"backend_sessions": [1]}},
    "hardware_text": {"provenance.json": {"hardware": "x"}},
    "environment_text": {"provenance.json": {"environment": "x"}},
    "code_text": {"provenance.json": {"code": "x"}},
    "tags_number": {"run.json": {"tags": 5}},
    "started_at_text": {"status.json": {"started_at": "a"}},
    "finished_started_at_text": {
        "status.json": {"state": "finished", "started_at": "a", "ended_at": 5.0}
    },
    "state_list": {"status.json": {"state": ["finished"]}},
    "config_deep": {"config.json": DEEP},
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
        "hardware_text",
        "environment_text",
        "code_text",
        "tags_number",
        "started_at_text",
        "finished_started_at_text",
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
        "hardware_text",
        "environment_text",
        "code_text",
        "tags_number",
        "started_at_text",
        "finished_started_at_text",
        "config_deep",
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
    status = {"state": "finished", "started_at": "a", "ended_at": 5.0}
    provenance = {"hardware": "x", "backend_sessions": [{"backend": {"backend": "cpu"}}, 1]}
    _two_runs(store, tmp_path, {"status.json": status, "provenance.json": provenance})
    _, rows = _poll(store)
    row = rows[CRAFTED]
    assert (row["started_at"], row["ended_at"], row["duration_s"]) == (None, 5.0, None)
    # The latest session cannot be read, so it registered no backend: an earlier
    # session's does not stand in for it.
    assert (row["backend"], row["backend_status"]) == (None, "unverified")
    assert row["gpu"] is None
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


def test_a_record_nested_too_deep_leaves_one_run_out(store, tmp_path, capsys):
    """A line of the event log that cannot be parsed at all stops that run alone."""
    _two_runs(store, tmp_path, {"events.jsonl": DEEP + "\n"})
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
