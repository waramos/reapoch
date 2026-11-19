"""The first ten minutes: the overview, `tt demo`, the hint after a run, readable `tt status`."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest

from training_tracker.launcher import cli, demo_cli, read_cli
from training_tracker.store import list_runs

ROOT = Path(__file__).resolve().parents[1]


def _only_run():
    (reader,) = list_runs()
    return reader


def _commands() -> set[str]:
    sub = next(a for a in cli.build_parser()._actions if getattr(a, "choices", None))
    return set(sub.choices)


# --- the overview ----------------------------------------------------------


def test_no_argument_prints_the_overview_and_exits_zero(capsys):
    assert cli.main([]) == 0
    out = capsys.readouterr()
    lines = out.out.splitlines()
    assert len(lines) <= 40 and max(map(len, lines)) <= 80
    assert "tt COMMAND -h" in out.out and out.err == ""
    for name in ("demo", "doctor", "run", "ls", "show", "metrics", "logs", "compare", "serve"):
        assert name in lines[2:12] or any(re.match(rf"\s+{name}\s", line) for line in lines)


def test_every_command_of_the_parser_is_in_the_overview():
    words = set(re.findall(r"[a-z][a-z-]*", demo_cli.OVERVIEW))
    assert _commands() - words == set()


def test_dash_h_keeps_the_full_help(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["-h"])
    assert stop.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith(demo_cli.OVERVIEW)
    assert "positional arguments" in out
    for phrase in (
        "everything recorded about one run",
        "start here when asked what happened in a run",
        "a metric's values over time",
        "what the run printed, and its traceback",
        "results of model analyses, if any were run",
    ):
        assert phrase in out
        assert phrase in demo_cli.OVERVIEW

    with pytest.raises(SystemExit) as sub_stop:
        cli.main(["ls", "-h"])
    assert sub_stop.value.code == 0
    assert not capsys.readouterr().out.startswith(demo_cli.OVERVIEW)


def test_an_unknown_command_is_still_an_error(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["nonesuch"])
    assert stop.value.code == 2


# --- tt demo ---------------------------------------------------------------


def test_demo_records_a_finished_run_with_everything_a_reader_needs(store, capsys):
    started = time.monotonic()
    assert cli.main(["demo"]) == 0
    assert time.monotonic() - started < 20
    reader = _only_run()
    assert reader.status()["state"] == "finished"
    assert reader.meta()["project"] == "demo"
    summary = reader.summary()
    assert {"train/loss", "val/loss", "val/accuracy"} <= set(summary)
    assert summary["train/loss"]["count"] == 160 and summary["val/accuracy"]["count"] == 8
    declared = json.loads(reader.paths.root.joinpath("declarations.json").read_text("utf-8"))
    assert declared["task"] == "classification"
    assert declared["metrics"]["val/accuracy"]["direction"] == "max"
    assert declared["primary"] == "val/accuracy"
    phases = {
        name
        for line in reader.paths.root.joinpath("metrics", "timing.jsonl")
        .read_text("utf-8")
        .split("\n")
        if line
        for name in json.loads(line).get("phases", {})
    }
    assert "compute" in phases
    err = capsys.readouterr().err
    # The demo says itself that it ran on the CPU; it never ran a device check.
    assert reader.provenance()["backend"]["backend"] == "cpu"
    assert cli.main(["ls", "--json"]) == 0
    row = json.loads(capsys.readouterr().out)[0]
    assert row["backend"] == "cpu" and row["backend_status"] == "reported"
    assert f"[tt] run {reader.id} finished (exit code 0)" in err


def test_demo_takes_the_overrides_of_tt_run(store):
    assert cli.main(["demo", "lr=0.5", "epochs=2", "seed=3"]) == 0
    reader = _only_run()
    config = json.loads(reader.paths.config_json.read_text("utf-8"))
    assert (config["lr"], config["epochs"], config["seed"]) == (0.5, 2, 3)
    assert reader.summary()["val/loss"]["count"] == 2


def test_demo_is_repeatable_for_one_seed(store):
    assert cli.main(["demo", "epochs=2"]) == 0
    assert cli.main(["demo", "epochs=2"]) == 0
    first, second = (r.summary()["val/loss"]["last"] for r in list_runs())
    assert first == second


def test_the_demo_runs_without_supervision(tmp_path):
    home = tmp_path / "home"
    env = {
        **os.environ,
        "TT_HOME": str(home),
        "TT_CONFIG_DIR": str(tmp_path / "config"),
        "PYTHONPATH": str(ROOT / "src"),
    }
    for var in ("TT_RUN_DIR", "TT_SUPERVISED", "TT_RESUME", "TT_RESUME_FROM"):
        env.pop(var, None)
    done = subprocess.run(
        [sys.executable, "-m", "training_tracker.demo", "epochs=1"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    (run_dir,) = (home / "runs").iterdir()
    status = json.loads((run_dir / "status.json").read_text("utf-8"))
    assert status["state"] == "finished"


def test_the_package_has_no_dependency():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    assert meta["project"].get("dependencies", []) == []
    source = (ROOT / "src" / "training_tracker" / "demo.py").read_text("utf-8")
    imported = set(re.findall(r"^(?:import|from) (\w+)", source, re.MULTILINE))
    assert imported <= set(sys.stdlib_module_names) | {"training_tracker"}


# --- the hint --------------------------------------------------------------


def test_demo_names_the_next_commands_with_the_run_id(store, capsys):
    assert cli.main(["demo", "epochs=1"]) == 0
    lines = capsys.readouterr().err.splitlines()
    run_id = _only_run().id
    assert "[tt] launching in the current environment" in lines
    assert lines[-3].startswith(f"[tt] run {run_id} finished")
    assert "val/accuracy: best " in lines[-2] and ", last " in lines[-2]
    assert lines[-1] == f"  next: tt show {run_id}, tt metrics {run_id}, tt serve"
    assert len(lines[-1]) <= 80


def _run_script(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("import training_tracker as tt\ntt.init(project='p').finish()\n", "utf-8")
    return script


def test_run_prints_the_hint_only_on_a_terminal(store, tmp_path, capsys, monkeypatch):
    script = _run_script(tmp_path)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    assert cli.main(["run", "--quiet", "--", sys.executable, str(script)]) == 0
    err = capsys.readouterr().err
    assert "[tt] launching in the current environment" in err
    assert "finished (exit code 0)" in err and "next:" not in err
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    assert cli.main(["run", "--quiet", "--", sys.executable, str(script)]) == 0
    lines = capsys.readouterr().err.splitlines()
    assert lines[-2].endswith("finished (exit code 0)")
    assert re.fullmatch(r"  next: tt show (\S+), tt metrics \1, tt serve", lines[-1])


def test_a_run_that_failed_to_start_still_gets_the_hint(store, capsys, monkeypatch):
    # Its directory exists, and `tt show` is how to read why it failed.
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    assert cli.main(["run", "--quiet", "--", "no-such-program-for-tt-tests"]) != 0
    assert "  next: tt show " in capsys.readouterr().err


# --- tt serve --------------------------------------------------------------


def test_serve_prints_its_address_as_one_full_url(store, capsys, monkeypatch):
    uvicorn = pytest.importorskip("uvicorn")
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    assert cli.main(["serve", "--no-browser", "--port", "8123"]) == 0
    line = next(x for x in capsys.readouterr().out.splitlines() if "dashboard at" in x)
    assert re.search(r"dashboard at http://127\.0\.0\.1:8123(\s|$)", line)


# --- tt status in words ----------------------------------------------------


def test_duration_text():
    text = read_cli._duration_text
    assert [text(None), text(0), text(12.9), text(185), text(3725)] == [
        "-",
        "0s",
        "12s",
        "3m 05s",
        "1h 02m",
    ]


def test_status_text_has_no_raw_values(store, capsys, monkeypatch):
    monkeypatch.setattr("training_tracker.store.reader.process_started", lambda pid: None)
    monkeypatch.setattr("training_tracker.store.reader.pid_alive", lambda pid: True)
    root = store / "runs" / "r1"
    (root / "metrics").mkdir(parents=True)
    (root / "run.json").write_text('{"name": "r1", "project": "p", "created": 1}', "utf-8")
    now = time.time()
    (root / "status.json").write_text(
        json.dumps({"state": "running", "pid": 1, "started_at": now - 185, "last_step": 7}),
        "utf-8",
    )
    (root / "metrics" / "scalars.jsonl").write_text('{"step":7,"t":1,"m":{"a":1}}\n', "utf-8")
    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    row = next(line for line in out.splitlines() if line.startswith("r1"))
    assert "3m 0" in row and "alive" in row and "None" not in row and "True" not in row
    assert not re.search(r"\b1[0-9]{9}\b", row)
    assert out.splitlines()[-1] == "queue (tt queue): nothing waiting, no worker running"
    assert cli.main(["status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["runs"][0]["alive"] is True


# --- tt doctor -------------------------------------------------------------


def test_doctor_prints_bug_report_block_os_and_packages(store, capsys, monkeypatch):
    import builtins
    import importlib.metadata
    import platform

    from training_tracker import __version__

    def fake_version(name: str) -> str:
        if name == "torch":
            return "2.5.0+test"
        if name == "numpy":
            return "2.1.0"
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", fake_version)
    monkeypatch.setattr(
        "training_tracker.probes.hardware.system_info",
        lambda refresh=True: {
            "os": "TestOS 9.9",
            "cpu": "FakeCPU",
            "fingerprint": "fake",
        },
    )
    monkeypatch.setattr("training_tracker.probes.probe_candidates", lambda: [])

    original_import = builtins.__import__
    blocked = {"torch", "transformers", "lightning", "sentence_transformers", "numpy"}

    def guarded_import(name, *args, **kwargs):
        assert name.split(".")[0] not in blocked, f"tt doctor imported {name}"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0] == f"reapoch {__version__}"
    block = "\n".join(lines[:11])
    assert platform.python_version() in block
    assert platform.python_implementation() in block
    assert platform.system() in block
    assert platform.release() in block
    assert platform.machine() in block
    assert "torch                  2.5.0+test" in block
    assert "transformers           not installed" in block
    assert "lightning              not installed" in block
    assert "sentence-transformers  not installed" in block
    assert "numpy                  2.1.0" in block
    assert "os           TestOS 9.9" in out
