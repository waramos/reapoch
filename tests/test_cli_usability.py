"""CLI usability: bounded listings, rm safety and dry-run, help examples, suggestions, errors."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pytest

from training_tracker.launcher import cli
from training_tracker.paths import trash_dir
from training_tracker.store import RunReader, list_runs


def _write_run(
    home: Path,
    run_id: str,
    *,
    name: str | None = None,
    created: float = 1.0,
    state: str = "finished",
    archived: bool = False,
    status_extra: dict | None = None,
    metrics: dict[str, float] | None = None,
) -> RunReader:
    root = home / "runs" / run_id
    (root / "metrics").mkdir(parents=True, exist_ok=True)
    (root / "run.json").write_text(
        json.dumps(
            {
                "id": run_id,
                "name": name or run_id,
                "project": "demo",
                "created": created,
            }
        ),
        encoding="utf-8",
    )
    status = {"state": state, **(status_extra or {})}
    if state == "finished":
        status.setdefault("started_at", created)
        status.setdefault("ended_at", created + 2.0)
    (root / "status.json").write_text(json.dumps(status), encoding="utf-8")
    if archived:
        (root / "annotations.jsonl").write_text(
            json.dumps({"t": created, "archived": True}) + "\n",
            encoding="utf-8",
        )
    if metrics is not None:
        (root / "metrics" / "scalars.jsonl").write_text(
            json.dumps({"step": 0, "t": created + 1.0, "m": metrics}) + "\n",
            encoding="utf-8",
        )
    return RunReader(root)


def _subcommand_paths(
    parser: argparse.ArgumentParser, prefix: tuple[str, ...] = ()
) -> list[tuple[str, ...]]:
    paths: list[tuple[str, ...]] = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, subparser in action.choices.items():
                path = (*prefix, name)
                paths.append(path)
                paths.extend(_subcommand_paths(subparser, path))
    return paths


# --- Item 1: bounded listings ----------------------------------------------


def test_ls_reports_when_runs_are_left_out_and_keeps_json_a_list(store, capsys):
    for i in range(25):
        _write_run(store, f"20261117-1200{i:02d}-aaaa", name=f"run-{i:02d}", created=float(i + 1))

    assert cli.main(["ls"]) == 0
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    assert lines[-1] == "showing 20 of 25 runs (-n N to show more)"

    assert cli.main(["ls", "-n", "30"]) == 0
    full_out = capsys.readouterr().out
    assert "showing " not in full_out
    assert "run-00" in full_out and "run-24" in full_out

    assert cli.main(["ls", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, list) and len(payload) == 20
    assert all(row["listing"] == {"total": 25, "limit": 20, "truncated": True} for row in payload)
    assert cli.main(["ls", "--json", "-n", "30"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert all(row["listing"] == {"total": 25, "limit": 30, "truncated": False} for row in payload)


def test_ls_archived_runs_are_not_counted_without_all(store, capsys):
    for i in range(15):
        _write_run(store, f"20261117-1200{i:02d}-bbbb", created=float(i + 1))
    for i in range(15, 25):
        _write_run(store, f"20261117-1200{i:02d}-bbbb", created=float(i + 1), archived=True)

    assert cli.main(["ls"]) == 0
    assert "showing " not in capsys.readouterr().out

    assert cli.main(["ls", "--all"]) == 0
    expected = "showing 20 of 25 runs (-n N to show more)"
    assert capsys.readouterr().out.strip().splitlines()[-1] == expected


def test_metrics_summary_caps_at_50_in_text_unless_all(store, capsys):
    metrics = {f"m/{i:02d}": float(i) for i in range(55)}
    reader = _write_run(store, "20261117-120000-cccc", metrics=metrics)

    assert cli.main(["metrics", reader.id]) == 0
    out = capsys.readouterr().out
    assert "m/00" in out and "m/49" in out
    assert "m/50" not in out
    expected = "showing 50 of 55 metrics (5 left out; --all to show all)"
    assert out.strip().splitlines()[-1] == expected

    assert cli.main(["metrics", reader.id, "--all"]) == 0
    all_out = capsys.readouterr().out
    assert "m/54" in all_out and "left out" not in all_out

    # JSON keeps every metric summary.
    assert cli.main(["metrics", reader.id, "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["summary"]) == 55


# --- Item 2: tt rm safety and --dry-run ------------------------------------


def test_rm_refuses_running_or_created_with_live_process(store, capsys, monkeypatch):
    monkeypatch.setattr("training_tracker.store.reader.process_started", lambda pid: None)
    running = _write_run(
        store,
        "20261117-120001-dddd",
        state="running",
        status_extra={"pid": os.getpid(), "started_at": 1.0},
    )
    assert cli.main(["rm", running.id]) == 1
    err = capsys.readouterr().err
    assert "tt stop" in err and running.paths.root.is_dir()

    created_live = _write_run(
        store,
        "20261117-120002-eeee",
        state="created",
        status_extra={"supervisor_pid": os.getpid()},
    )
    assert cli.main(["rm", created_live.id]) == 1
    err = capsys.readouterr().err
    assert "tt stop" in err and created_live.paths.root.is_dir()

    # A created run with no live process can still be removed.
    created_dead = _write_run(
        store,
        "20261117-120003-ffff",
        state="created",
        status_extra={"pid": 2**22 + 999},
    )
    monkeypatch.setattr("training_tracker.store.reader.pid_alive", lambda pid: False)
    assert cli.main(["rm", created_dead.id]) == 0
    assert not created_dead.paths.root.exists()


def test_rm_dry_run_prints_and_moves_nothing(store, capsys):
    reader = _write_run(store, "20261117-120004-gggg")
    assert cli.main(["rm", "--dry-run", reader.id]) == 0
    out = capsys.readouterr().out
    assert f"would move {reader.id}" in out
    assert reader.paths.root.is_dir()
    assert not trash_dir().exists()
    assert [r.id for r in list_runs()] == [reader.id]

    running = _write_run(store, "20261117-120005-hhhh", state="running")
    assert cli.main(["rm", "--dry-run", running.id]) == 1
    assert "tt stop" in capsys.readouterr().err


# --- Item 4: examples in every subcommand's -h -----------------------------


def test_every_subcommand_help_has_an_example_and_root_unchanged(capsys):
    paths = _subcommand_paths(cli.build_parser())
    extra_sweep = [("sweep", action) for action in ("noise", "report", "continue", "ls")]
    all_paths = [*paths, *extra_sweep]
    assert len(all_paths) >= 42

    for path in all_paths:
        with pytest.raises(SystemExit) as stopped:
            cli.main([*path, "-h"])
        assert stopped.value.code == 0, path
        out = capsys.readouterr().out
        assert "example" in out.lower(), f"{path} -h is missing an example"
        expected_cmd = f"tt {' '.join(path)}"
        assert any(
            line.strip().startswith(expected_cmd) or f" {expected_cmd}" in line
            for line in out.splitlines()
        ), f"{path} -h has no runnable `{expected_cmd}` example"

    with pytest.raises(SystemExit) as root_stop:
        cli.main(["-h"])
    assert root_stop.value.code == 0
    root_out = capsys.readouterr().out
    assert "\nexamples:\n" not in root_out and "\nexample:\n" not in root_out


# --- Item 5: subcommand usage and difflib suggestions ----------------------


def test_unknown_option_prints_subcommand_usage_and_suggestion(capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["ls", "--bogus"])
    assert stopped.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("usage: tt ls ")
    assert "tt ls: error: unrecognized arguments: --bogus" in err

    with pytest.raises(SystemExit) as stopped:
        cli.main(["ls", "--jsn"])
    assert stopped.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("usage: tt ls ")
    assert "did you mean --json" in err

    with pytest.raises(SystemExit) as stopped:
        cli.main(["ls", "--bogus", "--json"])
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("usage: tt ls ")
    assert "tt ls: error:" in captured.err
    assert json.loads(captured.out)["error"]["kind"] == "usage"


def test_unknown_command_and_nested_subcommand_suggest_close_match(capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["lss"])
    assert stopped.value.code == 2
    assert "did you mean 'ls'" in capsys.readouterr().err

    with pytest.raises(SystemExit) as stopped:
        cli.main(["env", "lst"])
    assert stopped.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("usage: tt env ")
    assert "did you mean 'list'" in err

    with pytest.raises(SystemExit) as stopped:
        cli.main(["sweep", "noise", "--bogus"])
    assert stopped.value.code == 2
    assert capsys.readouterr().err.startswith("usage: tt sweep noise ")


# --- Item 6 & Item 7: JSON error hints/candidates and exit codes -----------


def test_json_error_documents_include_hint_and_candidates(store, capsys):
    r1 = _write_run(store, "20261117-120010-dup1", name="same", metrics={"loss": 1.0, "acc": 0.5})
    r2 = _write_run(store, "20261117-120011-dup2", name="same")

    assert cli.main(["show", "missing", "--json"]) == 3
    err = json.loads(capsys.readouterr().out)["error"]
    assert err["kind"] == "not_found" and err["hint"] == "tt ls"

    assert cli.main(["show", "same", "--json"]) == 4
    err = json.loads(capsys.readouterr().out)["error"]
    assert err["kind"] == "ambiguous" and set(err["candidates"]) == {r1.id, r2.id}

    assert cli.main(["metrics", r1.id, "nope", "--json"]) == 3
    err = json.loads(capsys.readouterr().out)["error"]
    assert err["kind"] == "not_found" and err["candidates"] == ["loss", "acc"]

    assert cli.main(["compare", r1.id, "trash:nope", "--json"]) == 3
    err = json.loads(capsys.readouterr().out)["error"]
    assert err["kind"] == "not_found" and err["hint"] == "tt restore"

    assert cli.main(["energy", "same", "--json"]) == 4
    err = json.loads(capsys.readouterr().out)["error"]
    assert err["kind"] == "ambiguous" and set(err["candidates"]) == {r1.id, r2.id}


def test_stop_rm_restore_exit_codes_for_not_found_and_ambiguous(store, capsys):
    _write_run(store, "20261117-120020-same", name="dup")
    _write_run(store, "20261117-120021-same", name="dup")

    for cmd in ("stop", "rm"):
        assert cli.main([cmd, "missing"]) == 3
        capsys.readouterr()
        assert cli.main([cmd, "dup"]) == 4
        capsys.readouterr()

    assert cli.main(["restore", "missing"]) == 3
    capsys.readouterr()
    assert cli.main(["rm", "20261117-120020-same"]) == 0
    assert cli.main(["rm", "20261117-120021-same"]) == 0
    capsys.readouterr()
    assert cli.main(["restore", "dup"]) == 4
