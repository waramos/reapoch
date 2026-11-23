"""Code identity and the limits of comparing recorded provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from training_tracker._util import atomic_write_json, sha256_text
from training_tracker.launcher import cli
from training_tracker.probes import provenance
from training_tracker.report.page import build_html
from training_tracker.report.text import build_markdown
from training_tracker.store import RunReader
from training_tracker.store.compare import compare


@pytest.fixture
def git_readings(monkeypatch, tmp_path):
    readings = {"patch": "diff --git a/model.py b/model.py\n+changed\n", "untracked": ""}
    calls = []

    def fake(args, cwd):
        calls.append((args, cwd))
        if args == ["rev-parse", "--show-toplevel"]:
            output = str(tmp_path)
        elif args == ["rev-parse", "HEAD"]:
            if readings.get("unborn"):
                return subprocess.CompletedProcess(args, 1, stdout="")
            output = "a" * 40
        elif args[0] == "status":
            output = " M model.py"
        elif args[0] == "diff":
            output = readings["patch"]
        elif args[0] == "ls-files":
            output = readings["untracked"]
        else:
            output = "main"
        return subprocess.CompletedProcess(args, 0, stdout=output)

    monkeypatch.setattr(provenance, "run_git", fake)
    return readings, calls


def test_patch_hash_survives_patch_size_limit(git_readings, monkeypatch, tmp_path):
    readings, calls = git_readings
    monkeypatch.setattr(provenance, "_MAX_PATCH_BYTES", 1)
    info, patch = provenance.git_info(tmp_path)
    assert patch is None and info["patch_omitted"]
    assert info["patch_sha256"] == hashlib.sha256(readings["patch"].encode()).hexdigest()
    (args,) = [args for args, _ in calls if args[0] == "diff"]
    assert {"--binary", "--full-index", "--no-ext-diff", "--no-textconv", "HEAD"} <= set(args)
    readings["patch"] += "+another change\n"
    assert provenance.git_info(tmp_path)[0]["patch_sha256"] != info["patch_sha256"]


def test_unborn_repository_hashes_index_and_worktree_changes(git_readings, tmp_path):
    readings, calls = git_readings
    readings["unborn"] = True
    info, patch = provenance.git_info(tmp_path)
    assert info["commit"] is None
    assert info["patch_sha256"] == hashlib.sha256(patch.encode()).hexdigest()
    diffs = [args for args, _ in calls if args[0] == "diff"]
    assert len(diffs) == 2 and "--cached" in diffs[0] and "HEAD" not in diffs[1]


def test_untracked_hash_reads_only_names_and_sizes_and_retains_no_names(
    git_readings, tmp_path, monkeypatch
):
    readings, calls = git_readings
    (tmp_path / "untracked-example.dat").write_bytes(b"abc")
    readings["untracked"] = "untracked-example.dat\0"

    def forbidden(*args, **kwargs):
        raise AssertionError("untracked contents must not be read")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    info, _ = provenance.git_info(tmp_path / "subdirectory")
    assert info["untracked_count"] == 1
    assert "untracked-example.dat" not in json.dumps(info)
    (tmp_path / "untracked-example.dat").write_bytes(b"xyz")
    assert provenance.git_info(tmp_path)[0]["untracked_sha256"] == info["untracked_sha256"]
    (tmp_path / "untracked-example.dat").write_bytes(b"longer")
    larger = provenance.git_info(tmp_path)[0]["untracked_sha256"]
    assert larger != info["untracked_sha256"]
    (tmp_path / "other-example.dat").write_bytes(b"longer")
    readings["untracked"] = "other-example.dat\0"
    assert provenance.git_info(tmp_path)[0]["untracked_sha256"] != larger
    assert all(cwd == tmp_path for args, cwd in calls if args[0] == "ls-files")


def make_reader(tmp_path, suffix, **record):
    root = tmp_path / f"20260101-000000-{suffix}"
    atomic_write_json(root / "run.json", {"name": suffix, "project": "p"})
    atomic_write_json(root / "status.json", {"state": "finished"})
    atomic_write_json(root / "provenance.json", record)
    return RunReader(root)


@pytest.mark.parametrize("field", ["patch_sha256", "untracked_sha256", "untracked_count"])
def test_same_commit_with_different_uncommitted_metadata_changes_code(tmp_path, field):
    code = {
        "commit": "a" * 40,
        "dirty": True,
        "patch_sha256": "b" * 64,
        "untracked_sha256": "c" * 64,
        "untracked_count": 1,
    }
    changed = {**code, field: 2 if field == "untracked_count" else "d" * 64}
    result = compare(
        [make_reader(tmp_path, "aaaa", code=code), make_reader(tmp_path, "bbbb", code=changed)]
    )
    assert result["what_changed"] == ["code"]
    assert next(r for r in result["provenance"]["code"] if r["key"] == field)["differs"]


def test_old_dirty_runs_and_untracked_files_have_separate_cautions(tmp_path):
    old = make_reader(tmp_path, "aaaa", code={"commit": "a" * 40, "dirty": True})
    new = make_reader(
        tmp_path, "bbbb", code={"dirty": True, "patch_sha256": "b" * 64, "untracked_count": 2}
    )

    # The same list also carries cautions about the backend; those are not under test here.
    def about_code_and_data(readers):
        return [c for c in compare(readers)["cautions"] if c["section"] in ("code", "data")]

    cautions = about_code_and_data([old, new])
    assert [(c["run"], c["section"], c["kind"]) for c in cautions] == [
        (old.id, "code", "missing_patch_hash"),
        (new.id, "code", "untracked_files"),
    ]
    assert all(set(c) == {"run", "section", "kind", "text"} for c in cautions)
    assert about_code_and_data([make_reader(tmp_path, "cccc")]) == []


def test_runs_started_outside_a_repository_are_not_shown_as_the_same_code(tmp_path):
    bare = [make_reader(tmp_path, name, code={"available": False}) for name in ("aaaa", "bbbb")]
    result = compare(bare)
    cautions = [c for c in result["cautions"] if c["section"] == "code"]
    assert [(c["run"], c["kind"]) for c in cautions] == [
        (bare[0].id, "code_not_recorded"),
        (bare[1].id, "code_not_recorded"),
    ]
    assert "outside a git repository" in cautions[0]["text"]
    # Nothing recorded on either side is still not a difference.
    assert "code" not in result["what_changed"]


def test_cautions_appear_in_cli_and_both_reports(tmp_path, monkeypatch, capsys):
    readers = [make_reader(tmp_path, suffix, code={"dirty": True}) for suffix in ("aaaa", "bbbb")]
    monkeypatch.setattr(cli, "_resolve", lambda ref: readers[int(ref)])
    assert cli.cmd_compare(argparse.Namespace(runs=["0", "1"], json=False)) == 0
    outputs = [
        capsys.readouterr().out,
        build_html(readers, "example"),
        build_markdown(readers, "example"),
    ]
    for output in outputs:
        assert "cautions" in output.lower()
        for caution in compare(readers)["cautions"]:
            assert caution["run"] in output and caution["text"] in output
    assert cli.cmd_compare(argparse.Namespace(runs=["0", "1"], json=True)) == 0
    assert json.loads(capsys.readouterr().out)["cautions"] == compare(readers)["cautions"]


def test_html_cautions_escape_run_ids_and_text():
    from training_tracker.report.page import _comparison_cautions

    output = _comparison_cautions(
        {
            "cautions": [
                {"run": "<run>", "section": "code", "text": "<script>example</script>"},
            ]
        }
    )
    assert "<script>" not in output and "&lt;script&gt;" in output


def test_a_clean_run_from_before_the_patch_hash_matches_a_clean_run_of_today(tmp_path):
    commit = "a" * 40
    old = make_reader(tmp_path, "aaaa", code={"commit": commit, "dirty": False})
    new = make_reader(
        tmp_path,
        "bbbb",
        code={
            "commit": commit,
            "dirty": False,
            "patch_sha256": sha256_text(""),
            "untracked_count": 0,
            "untracked_sha256": sha256_text("[]"),
        },
    )
    assert "code" not in compare([old, new])["what_changed"]


def test_an_unrecorded_patch_hash_is_a_caution_not_a_difference(tmp_path):
    commit = "a" * 40
    old = make_reader(tmp_path, "aaaa", code={"commit": commit, "dirty": True})
    new = make_reader(
        tmp_path, "bbbb", code={"commit": commit, "dirty": True, "patch_sha256": "b" * 64}
    )
    result = compare([old, new])
    assert "code" not in result["what_changed"]
    assert (old.id, "missing_patch_hash") in [(c["run"], c["kind"]) for c in result["cautions"]]
