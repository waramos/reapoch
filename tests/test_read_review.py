"""Defects found in review of the read commands, each with the case that showed it."""

import json
import os
import sys
import time

import pytest

from training_tracker.launcher import cli, read_cli
from training_tracker.store import read_output
from training_tracker.store import reader as reader_module
from training_tracker.store.reader import RunReader

ESC = "\x1b"


def make_run(home, name, state="finished", status=None, launch=None):
    root = home / "runs" / name
    (root / "metrics").mkdir(parents=True)
    (root / "run.json").write_text(
        json.dumps({"name": name, "project": "demo", "created": 1}), encoding="utf-8"
    )
    (root / "status.json").write_text(
        json.dumps({"state": state, "started_at": 1, "ended_at": 4, **(status or {})}),
        encoding="utf-8",
    )
    if launch is not None:
        (root / "launch.json").write_text(json.dumps(launch), encoding="utf-8")
    return RunReader(root)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.Path, "home", classmethod(lambda cls: tmp_path / "fake-home"))
    return tmp_path


def lines(out):
    return out.splitlines()


# --- 1: control characters -------------------------------------------------


def test_safe_text_keeps_newline_and_tab_and_escapes_the_rest():
    assert read_output.safe_text("a\tb\nc") == "a\tb\nc"
    assert read_output.safe_text("\x1b]0;t\x07\x1b[2J\x9b\x7f\x00") == (
        "\\x1b]0;t\\x07\\x1b[2J\\x9b\\x7f\\x00"
    )


def test_run_text_never_reaches_the_terminal_with_a_control_character(home, capsys):
    bad = f"x{ESC}[2Jy"
    reader = make_run(home, "alpha", status={"failure": {"type": "E", "message": bad}})
    meta = json.loads(reader.paths.run_json.read_text("utf-8"))
    meta.update(name=bad, tags=[bad], question=bad)
    reader.paths.run_json.write_text(json.dumps(meta), encoding="utf-8")
    reader.paths.config_json.write_text(json.dumps({bad: bad}), encoding="utf-8")
    reader.paths.scalars.write_text(
        json.dumps({"step": 1, "t": 1.0, "m": {f"m{ESC}]0;title\x07": 1.0}}) + "\n",
        encoding="utf-8",
    )
    reader.paths.stdout.write_bytes(f"hello {ESC}[2J\n{ESC}]0;title\x07\n".encode())
    reader.paths.stderr.write_text(
        f'Traceback (most recent call last):\n  File "/p/t.py", line 3, in f\nE: {bad}\n',
        encoding="utf-8",
    )
    make_run(home, "beta")
    sequences = [
        ["ls"],
        ["show", "alpha"],
        ["metrics", "alpha"],
        ["metrics", "alpha", f"m{ESC}]0;title\x07"],
        ["metrics", "alpha", f"nothing{ESC}[2J"],
        ["compare", "alpha", "beta"],
        ["logs", "alpha"],
        ["logs", "alpha", "--head"],
        ["logs", "alpha", "--traceback"],
        ["logs", "alpha", "--follow"],
        ["wait", "alpha"],
        ["diagnose", "alpha"],
        ["energy", "alpha"],
    ]
    for words in sequences:
        cli.main(words)
        captured = capsys.readouterr()
        assert ESC not in captured.out + captured.err, words
        assert "\x07" not in captured.out + captured.err, words
    cli.main(["logs", "alpha", "--lines", "5"])
    assert "\\x1b[2J" in capsys.readouterr().out


def test_json_output_is_not_rewritten(home, capsys):
    reader = make_run(home, "alpha")
    reader.paths.stdout.write_bytes(f"a{ESC}b\n".encode())
    assert cli.main(["logs", "alpha", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["streams"]["stdout"] == f"a{ESC}b"


# --- 3 and 4: the tail and the traceback keep the newest text --------------


def test_the_tail_of_both_streams_keeps_the_newest_lines(home, capsys):
    reader = make_run(home, "alpha")
    body = "".join(f"line {i:05d}\n" for i in range(5000))  # 60 KB
    reader.paths.stdout.write_text(body, encoding="utf-8")
    reader.paths.stderr.write_text("err\n", encoding="utf-8")
    assert cli.main(["logs", "alpha", "--lines", "5000", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)["streams"]["stdout"]
    assert out.endswith("line 04999")
    assert len(out.encode()) <= 32768 + 100 and "line 04998" in out


def test_a_cut_traceback_keeps_its_exception_line_within_the_budget(home, capsys):
    reader = make_run(home, "alpha")
    frames = "".join(f'  File "/p/m{i}.py", line {i}, in f{i}\n    call()\n' for i in range(6))
    reader.paths.stderr.write_text(
        "Traceback (most recent call last):\n" + frames + "ValueError: the end\n",
        encoding="utf-8",
    )
    assert cli.main(["logs", "alpha", "--traceback", "--max-bytes", "200", "--json"]) == 0
    text = json.loads(capsys.readouterr().out)["traceback"]
    assert len(text.encode()) <= 200
    assert text.endswith("ValueError: the end") and text.startswith("[truncated]")


# --- 7, 8, 16: which runs are still alive ----------------------------------


def old_files(reader):
    for path in reader.paths.root.rglob("*"):
        if path.is_file():
            os.utime(path, (1, 1))


def test_a_clock_that_stepped_back_does_not_hide_a_dead_run(home, monkeypatch):
    reader = make_run(home, "alpha", state="running", status={"pid": 4321})
    monkeypatch.setattr(reader_module, "pid_alive", lambda pid: False)
    future = time.time() + 3600
    os.utime(reader.paths.status_json, (future, future))
    assert reader.state() == "stale"


def test_a_reused_process_id_is_not_the_run(home, monkeypatch):
    reader = make_run(home, "alpha", state="running", status={"pid": 4321, "started_at": 1000.0})
    old_files(reader)
    monkeypatch.setattr(reader_module, "pid_alive", lambda pid: True)
    monkeypatch.setattr(reader_module, "process_started", lambda pid: 5000.0)
    assert reader.state() == "stale"
    monkeypatch.setattr(reader_module, "process_started", lambda pid: 999.0)
    assert reader.state() == "running"
    # A resumed run keeps its first start, so its process is allowed to be younger.
    reader.paths.status_json.write_text(
        json.dumps({"state": "running", "pid": 4321, "started_at": 1000.0, "resumes": 1}),
        encoding="utf-8",
    )
    old_files(reader)
    monkeypatch.setattr(reader_module, "process_started", lambda pid: 5000.0)
    assert reader.state() == "running"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_the_start_time_of_this_process_is_read_from_proc():
    began = reader_module.process_started(os.getpid())
    assert began is not None and time.time() - 86400 * 30 < began <= time.time() + 1


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_a_process_that_began_after_the_run_is_not_the_run(home):
    reader = make_run(
        home,
        "alpha",
        state="running",
        status={"pid": os.getpid(), "started_at": time.time() - 3600},
    )
    old_files(reader)
    assert reader.state() == "stale"


def test_a_run_that_never_started_is_stale_and_wait_ends(home, monkeypatch, capsys):
    reader = make_run(
        home, "alpha", state="created", status={"supervisor_pid": 4321}, launch={"command": ["x"]}
    )
    monkeypatch.setattr(reader_module, "pid_alive", lambda pid: False)
    assert reader.state() == "created"  # just made: a supervisor may be starting it
    old_files(reader)
    assert reader.state() == "stale"
    assert cli.main(["wait", "alpha", "--json"]) == 5
    assert json.loads(capsys.readouterr().out)["runs"][0]["state"] == "stale"
    monkeypatch.setattr(reader_module, "pid_alive", lambda pid: True)
    assert reader.state() == "created"


# --- 13: -n 0 and a removed run --------------------------------------------


def test_ls_with_a_limit_of_zero_shows_no_run(home, capsys):
    make_run(home, "alpha")
    assert cli.main(["ls", "-n", "0", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert cli.main(["ls", "-n", "1", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 1


def test_wait_ends_with_not_found_when_the_run_is_removed(home, monkeypatch, capsys):
    monkeypatch.setattr(reader_module, "process_started", lambda pid: None)
    import shutil

    reader = make_run(home, "alpha", state="running", status={"pid": os.getpid()})
    monkeypatch.setattr(
        read_cli.time, "sleep", lambda delay: shutil.rmtree(reader.paths.root, ignore_errors=True)
    )
    assert cli.main(["wait", "alpha", "--json"]) == 3
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "not_found" and "gone" in error["message"]


# --- 14: records that are not what they should be --------------------------


def test_odd_records_are_skipped_not_raised(home, capsys):
    reader = make_run(home, "alpha")
    reader.paths.scalars.write_text(
        "[]\n3\n"
        + '{"step": null, "t": null, "m": {"x": 1}}\n'
        + '{"step": 2, "t": null, "m": null}\n'
        + '{"step": 3, "t": 3.0, "m": {"x": 5}}\n',
        encoding="utf-8",
    )
    reader.paths.events.write_text(
        '[]\n{"type": "resume", "from_step": null, "t": null}\n'
        '{"type": "resume", "from_step": 9, "t": null}\n',
        encoding="utf-8",
    )
    reader.paths.annotations.write_text('[]\n{"tags": null, "note": null}\n', encoding="utf-8")
    assert reader.summary()["x"]["count"] == 1
    assert reader.annotations()["note"] == ""
    assert cli.main(["metrics", "alpha"]) == 0


def test_show_survives_null_peaks_and_fingerprints(home, capsys):
    reader = make_run(home, "alpha", status={"peaks": {"gpu/temp_c": None}})
    reader.paths.provenance_json.write_text(
        json.dumps({"datasets": {"d": {"files": None, "sha256": None}}}), encoding="utf-8"
    )
    reader.paths.checkpoint_manifest.parent.mkdir(parents=True)
    reader.paths.checkpoint_manifest.write_text(
        json.dumps({"step": None, "file": "a.pt", "size": None}) + "\n", encoding="utf-8"
    )
    assert cli.main(["show", "alpha"]) == 0
    assert cli.main(["show", "alpha", "--json"]) == 0


# --- 17: following a run that has only just started ------------------------


def test_follow_waits_for_the_log_files_of_a_run_that_is_starting(home, monkeypatch, capsys):
    reader = make_run(
        home, "alpha", state="running", status={"pid": os.getpid()}, launch={"command": ["x"]}
    )
    states = iter(["running", "running", "finished"])
    monkeypatch.setattr(RunReader, "state", lambda self: next(states, "finished"))

    def appear(_):
        reader.paths.stdout.write_bytes(b"first\n")
        reader.paths.stderr.write_bytes(b"")

    monkeypatch.setattr(read_cli.time, "sleep", appear)
    assert cli.main(["logs", "alpha", "--follow"]) == 0
    out = capsys.readouterr().out
    assert "not captured" not in out and "first" in out


def test_follow_of_a_run_that_ends_without_output_says_so(home, monkeypatch, capsys):
    make_run(home, "alpha", state="failed", launch={"command": ["x"]})
    assert cli.main(["logs", "alpha", "--follow"]) == 5
    assert "not captured" in capsys.readouterr().out


# --- 18: which frame of a traceback is the user's --------------------------

FULL = (
    "Traceback (most recent call last):\n"
    '  File "/proj/train.py", line 67, in main\n    model(x)\n'
    '  File "/env/lib/python3.12/site-packages/torch/nn/linear.py", line 134, in forward\n'
    "    return F.linear()\nRuntimeError: boom\n"
)
BARE = (
    "Traceback (most recent call last):\n"
    '  File "train.py", line 67, in main\n    model(x)\n'
    '  File "module.py", line 9, in _call\n    forward()\n'
    '  File "linear.py", line 134, in forward\n    return F.linear()\nRuntimeError: boom\n'
)


def test_frame_with_full_paths_is_chosen_by_path():
    info = read_output.frame_info(FULL, ["python", "train.py"])
    assert info["frame_basis"] == "path" and info["frame"]["file"] == "/proj/train.py"


def test_frame_with_bare_names_is_chosen_by_the_script_name():
    info = read_output.frame_info(BARE, ["python", "/some/dir/train.py", "lr=1"])
    assert info["frame_basis"] == "script"
    assert info["frame"] == {"file": "train.py", "line": 67, "function": "main"}


def test_frame_with_bare_names_and_no_match_is_the_outermost_and_says_so():
    info = read_output.frame_info(BARE, ["python", "-m", "pkg.entry"])
    assert info["frame_basis"] == "outermost" and info["frame"]["file"] == "train.py"
    info = read_output.frame_info(BARE, ["python", "other.py"])
    assert info["frame_basis"] == "outermost"


def test_logs_and_diagnose_do_not_call_a_library_frame_the_users(home, capsys):
    reader = make_run(home, "alpha", state="failed", launch={"command": ["python", "other.py"]})
    reader.paths.stderr.write_text(BARE, encoding="utf-8")
    assert cli.main(["logs", "alpha", "--traceback", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["frame_basis"] == "outermost"
    assert cli.main(["logs", "alpha", "--traceback"]) == 0
    out = capsys.readouterr().out
    assert "cannot be told" in out and "Innermost user frame" not in out
    assert cli.main(["diagnose", "alpha", "--json"]) == 0
    text = capsys.readouterr().out
    assert "cannot be told" in text and "innermost frame in the user's own code" not in text
