"""Privacy boundaries for older records, exports and local report output."""

from __future__ import annotations

import json
import math
import shlex
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from training_tracker import report
from training_tracker._util import atomic_write_json, sha256_file
from training_tracker.launcher import cli, envspec, trace_cli
from training_tracker.probes import provenance
from training_tracker.report.text import build_log_entry
from training_tracker.store import RunReader, find_run, list_runs
from training_tracker.store.bundle import export_run
from training_tracker.store.compare import compare, summarize
from training_tracker.store.lineage import reproduce
from training_tracker.store.shareable import (
    _PATH_ENV_VARS,
    shareable_environment,
    shareable_launch,
    shareable_name,
    shareable_provenance,
)


def record(store, run_id="20260101-000000-abcd", created=1.0, command=None):
    root = store / "runs" / run_id
    root.mkdir(parents=True)
    atomic_write_json(
        root / "run.json", {"id": run_id, "created": created, "name": "example", "project": "p"}
    )
    atomic_write_json(root / "status.json", {"state": "finished"})
    atomic_write_json(
        root / "provenance.json",
        {
            "environment": {"name": "D:/venvs/private/example", "packages": ["private-pkg==1"]},
            "command": {"argv": command or ["python", "train.py"]},
            "local": {"host": "placeholder-host"},
        },
    )
    return RunReader(root)


@pytest.mark.parametrize("keep_local", [False, True])
@pytest.mark.parametrize("include_packages", [False, True])
def test_export_package_opt_in_independent_of_local_details(
    store, tmp_path, keep_local, include_packages
):
    reader = record(store)
    archive = export_run(
        reader, tmp_path / "run.zip", keep_local=keep_local, include_packages=include_packages
    )
    with zipfile.ZipFile(archive) as bundle:
        values = [bundle.read(name) for name in bundle.namelist()]
        prov = json.loads(bundle.read("run/provenance.json"))
    env = prov["environment"]
    if include_packages:
        assert env["packages"] == ["private-pkg==1"]
    else:
        assert env["package_count"] == 1 and "packages" not in env
        assert not any(b"private-pkg" in value for value in values)
    assert ("local" in prov) is keep_local
    assert reader.provenance()["environment"]["packages"] == ["private-pkg==1"]


def test_export_cli_passes_package_opt_in(store, tmp_path):
    reader = record(store)
    target = tmp_path / "run.zip"
    assert cli.main(["export", reader.id, "--include-packages", "-o", str(target)]) == 0
    with zipfile.ZipFile(target) as archive:
        assert json.loads(archive.read("run/provenance.json"))["environment"]["packages"] == [
            "private-pkg==1"
        ]


def test_shared_package_counts_are_stable_and_optional():
    env = {"packages": ["private-pkg==1"], "freeze_sha256": "hash", "fingerprint": "id"}
    expected = {"package_count": 1, "freeze_sha256": "hash", "fingerprint": "id"}
    assert shareable_environment(env) == expected
    assert shareable_environment(expected) == expected
    assert shareable_environment(env, include_packages=True) == env
    assert shareable_provenance({"environment": env}, include_packages=True) == {"environment": env}
    assert shareable_environment({"packages": "malformed-private"}) == {"package_count": 0}


@pytest.mark.parametrize("source", ["launch", "provenance"])
def test_old_commands_are_redacted_in_logs_and_reproduction(store, monkeypatch, source, capsys):
    command = ["D:/private/env/python", "D:/private/train.py", "--token", "test-credential"]
    reader = record(store, command=command)
    if source == "launch":
        atomic_write_json(reader.paths.launch_json, {"command": command})
    monkeypatch.setattr(provenance, "git_info", lambda *a, **k: ({"available": False}, None))
    import training_tracker.probes.hardware as hardware

    monkeypatch.setattr(hardware, "system_info", lambda: {})
    draft = build_log_entry(reader, None)
    assert "test-credential" not in draft and "D:/private" not in draft
    assert "<redacted>" in draft
    result = reproduce(reader)
    assert "test-credential" not in json.dumps(result)
    assert result["command"][-1] == "<redacted>"
    assert "cannot be rerun as printed" in result["command_note"]
    assert result["reproducible"] is False
    trace_cli.cmd_repro(SimpleNamespace(run=reader.id, json=False))
    assert "cannot be rerun as printed" in capsys.readouterr().out


def test_the_printed_reproduction_command_is_quoted_for_a_shell(store, monkeypatch, capsys):
    """An imported run's command is someone else's text, and the line is printed to be pasted."""
    command = ["python", "train.py", "; echo owned", "$(whoami)", "two words"]
    reader = record(store, command=command)
    atomic_write_json(reader.paths.launch_json, {"command": command})
    monkeypatch.setattr(provenance, "git_info", lambda *a, **k: ({"available": False}, None))
    import training_tracker.probes.hardware as hardware

    monkeypatch.setattr(hardware, "system_info", lambda: {})
    capsys.readouterr()
    trace_cli.cmd_repro(SimpleNamespace(run=reader.id, json=False))
    lines = capsys.readouterr().out.splitlines()
    printed = lines[lines.index("to run it again:") + 1].strip()
    if sys.platform == "win32":
        # No spelling is safe in both PowerShell and cmd, so no line is offered for pasting.
        assert printed.startswith("(not shown as one line")
        shown = lines[lines.index("to run it again:") + 2].strip()
        assert json.loads(shown.removeprefix("arguments: "))[-3:] == command[-3:]
    else:
        assert shlex.split(printed)[-3:] == command[-3:]


def test_a_plain_command_is_still_printed_as_one_line(monkeypatch):
    assert trace_cli._for_pasting(["python", "train.py", "lr=0.1"]) == "python train.py lr=0.1"
    monkeypatch.setattr(trace_cli.sys, "platform", "win32")
    assert trace_cli._for_pasting(["python", "train.py", "lr=0.1"]) == "python train.py lr=0.1"
    for hostile in ("$(calc)", "%PATH%", "a b", "x&y", "`id`", 'say "hi"', "32,64", "@args.txt"):
        assert trace_cli._for_pasting(["python", hostile]).startswith("(not shown as one line")


def test_comparison_shortens_old_environment_paths(store):
    reader = record(store)
    assert summarize(reader)["environment"] == "example"
    result = compare([reader])
    assert "D:/venvs/private" not in json.dumps(result)
    assert any(
        row["key"] == "name" and row["values"] == ["example"]
        for row in result["provenance"]["environment"]
    )


@pytest.mark.parametrize("imported", [False, True])
def test_reproduction_uses_local_manifest_only_for_local_runs(
    store, tmp_path, monkeypatch, imported
):
    reader = record(store)
    manifest = tmp_path / "environment" / "pixi.toml"
    manifest.parent.mkdir()
    lock = manifest.with_name("pixi.lock")
    lock.write_text("placeholder lock", encoding="utf-8")
    atomic_write_json(
        reader.paths.provenance_json,
        {
            "environment": {
                "kind": "pixi",
                "lock_sha256": sha256_file(lock),
                "launched_as": {"kind": "pixi", "name": "example"},
            },
            "local": {
                "launched_as": {"kind": "pixi", "name": "example", "manifest": str(manifest)}
            },
        },
    )
    if imported:
        atomic_write_json(reader.paths.launch_json, {"imported": True})
    monkeypatch.setattr(provenance, "git_info", lambda *a, **k: ({"available": False}, None))
    import training_tracker.probes.hardware as hardware
    import training_tracker.store.lineage as lineage

    monkeypatch.setattr(hardware, "system_info", lambda: {})
    if imported:
        monkeypatch.setattr(lineage, "sha256_file", lambda p: pytest.fail("read imported manifest"))
    result = reproduce(reader)
    checks = {check["name"]: check for check in result["checks"]}
    if imported:
        assert "environment lockfile" not in checks
    else:
        assert checks["environment lockfile"]["status"] == "same"


def test_latest_uses_subsecond_creation_time_before_random_suffix(store):
    older = record(store, "20260101-000000-zzzz", 1.1)
    newer = record(store, "20260101-000000-aaaa", 1.2)
    assert [run.id for run in list_runs()] == [older.id, newer.id]
    assert find_run("latest").id == newer.id
    atomic_write_json(older.paths.run_json, {"created": 1.2})
    assert find_run("latest").id == older.id


@pytest.mark.parametrize("created", [None, "invalid", math.inf])
def test_bad_creation_times_sort_before_known_times(store, created):
    old = record(store, "20260101-000000-zzzz", created)
    new = record(store, "20260101-000000-aaaa", 1.0)
    assert [run.id for run in list_runs()] == [old.id, new.id]


def test_capture_and_sharing_use_the_same_environment_rules():
    assert provenance._ENV_LOCAL is _PATH_ENV_VARS
    for value in ["D:/venvs/example", "/opt/envs/example/", "example", "envs/example"]:
        assert provenance.bare_name(value) == shareable_name(value)
    for spec in [
        {"kind": "pixi", "name": "nested/example", "manifest": "/opt/pixi.toml"},
        {"kind": "venv", "path": "D:/venvs/example"},
        None,
    ]:
        assert (
            provenance.launched_as(spec) == shareable_launch({"environment": spec})["environment"]
        )


def test_report_output_in_store_uses_private_directories(store, tmp_path, monkeypatch):
    called = []
    original = report.private_mkdir

    def mkdir(path):
        called.append(path)
        original(path)

    monkeypatch.setattr(report, "private_mkdir", mkdir)
    inside = store / "reports" / "nested" / "report.md"
    outside = tmp_path / "public" / "report.md"
    report._write(inside, "private")
    report._write(outside, "public")
    assert called == [inside.parent]
    assert inside.read_text() == "private" and outside.read_text() == "public"


def test_analysis_terminal_shortens_the_home_directory(store, tmp_path, monkeypatch, capsys):
    reader = record(store)
    spec_file = tmp_path / "analysis.py"
    spec_file.write_text("", encoding="utf-8")
    home = tmp_path / "home-placeholder"
    interpreter = home / "envs" / "python"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(
        envspec, "from_flag", lambda flag: envspec.EnvSpec("python", path=str(interpreter))
    )
    monkeypatch.setattr(envspec, "build", lambda spec, command, env: (command, env))
    monkeypatch.setattr(trace_cli.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    args = SimpleNamespace(
        run=reader.id,
        spec=str(spec_file),
        env="example",
        backend=None,
        checkpoint="latest",
        what=None,
        option=[],
        check=False,
        json=False,
    )
    assert trace_cli.cmd_analyze(args) == 0
    output = capsys.readouterr().err
    assert str(home) not in output and "python:~" in output
