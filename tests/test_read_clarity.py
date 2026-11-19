"""Read-command explanations from synthetic records, without devices or connections."""

import json
import os

import pytest

from training_tracker.launcher import cli
from training_tracker.store.diagnose import _checkpoint_check, diagnose
from training_tracker.store.reader import RunReader


@pytest.fixture
def record(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    root = tmp_path / "runs" / "sample"
    root.mkdir(parents=True)
    write(root, "run.json", {"id": "sample", "created": 1})
    write(
        root,
        "status.json",
        {"state": "failed", "failure": {"type": "ExitCode", "message": "exit code 1"}},
    )
    return root


def write(root, name, value):
    (root / name).write_text(json.dumps(value) + "\n", encoding="utf-8")


@pytest.mark.parametrize("limit,count", [(20, 20), (0, 0), (30, 25)])
def test_ls_json_reports_truncation(record, capsys, limit, count):
    for index in range(24):
        root = record.parent / f"sample-{index}"
        root.mkdir()
        write(root, "run.json", {"id": root.name, "created": index + 2})
    assert cli.main(["ls", "--all", "--json", "-n", str(limit)]) == 0
    captured = capsys.readouterr()
    assert len(json.loads(captured.out)) == count
    assert captured.err == (
        f"showing {count} of 25 runs (-n N to show more)\n" if count < 25 else ""
    )


def test_ls_help_explains_all(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["ls", "-h"])
    assert error.value.code == 0
    assert "include archived runs (it does not lift the limit: see -n)" in " ".join(
        capsys.readouterr().out.split()
    )


@pytest.mark.parametrize(
    "ending",
    [
        "torch.OutOfMemoryError: CUDA out of memory. " + "x" * 320,
        "CustomError: bad\tvalue\x1b",
        "KeyboardInterrupt",
        "ValueError:",
        "    unfinished()",
    ],
)
def test_diagnose_captured_exception(record, ending):
    (record / "stderr.log").write_text(
        'Traceback (most recent call last):\n  File "/project/train.py", line 12, in fit\n'
        + ending
        + "\n",
        encoding="utf-8",
    )
    facts = diagnose(RunReader(record))["completion"]["facts"]
    assert next(f for f in facts if f["id"] == "failure")["type"] == "ExitCode"
    exceptions = [f for f in facts if f["id"] == "captured_exception"]
    if ending.startswith("    "):
        assert not exceptions
        return
    fact = exceptions[0]
    assert fact["source"] == "stderr.log"
    assert fact["type"] == ending.partition(":")[0]
    assert facts.index(fact) < next(i for i, f in enumerate(facts) if f["id"] == "failure_location")
    assert "\x1b" not in fact["text"] and "\t" not in fact["text"]
    if "x" * 320 in ending:
        assert "x" * 301 not in fact["text"] and "..." in fact["text"]
    if "CustomError" in ending:
        assert "bad\\tvalue\\x1b" in fact["text"]


def test_diagnose_oom_flag(record):
    write(record, "events.jsonl", {"type": "oom"})
    fact = next(f for f in diagnose(RunReader(record))["completion"]["facts"] if f["id"] == "oom")
    assert fact["source"] == "events.jsonl" and "out-of-memory" in fact["text"]


@pytest.mark.parametrize("pulled", [True, False])
def test_checkpoint_copy_explanation(record, capsys, pulled):
    if pulled:
        write(record, "launch.json", {"imported": True, "pulled_from": "rented"})
    (record / "checkpoints").mkdir()
    write(record / "checkpoints", "manifest.jsonl", {"file": "step.pt", "step": 1, "size": 1})
    fact = _checkpoint_check(RunReader(record), 1)
    if pulled:
        assert "1 checkpoint(s)" in fact["text"] and "not copied" in fact["text"]
        assert "tt pull --checkpoints" in fact["text"]
        assert "No intact checkpoint file remains" not in fact["text"]
        assert "launch.json" in fact["source"]
        assert cli.main(["verify", "sample"]) == 0
        text = capsys.readouterr().out
        assert "if it still exists" in text and "still on" not in text
    else:
        assert "No intact checkpoint file remains." in fact["text"]


def test_stale_pulled_copy(record, monkeypatch):
    write(record, "launch.json", {"imported": True, "pulled_from": "rented"})
    write(record, "status.json", {"state": "running", "host": "synthetic-remote", "started_at": 1})
    os.utime(record / "status.json", (100, 100))
    monkeypatch.setattr(
        "training_tracker.store.reader.socket.gethostname", lambda: "synthetic-local"
    )
    fact = next(
        f for f in diagnose(RunReader(record))["completion"]["facts"] if f["id"] == "pulled_copy"
    )
    assert fact["pulled_from"] == "rented" and fact["last_write_at"] == 100
    assert "rented" in fact["text"] and "1970-01-01" in fact["text"]
    assert "pull again" in fact["text"] and "launch.json" in fact["source"]


def test_show_comparison_units_ratio_and_note(record, capsys):
    event = {
        "type": "preflight_comparison",
        "estimated_allocator_bytes": 1402591232.0,
        "measured_peak_bytes": 3179403264.0,
        "allocator_measured_to_estimated_ratio": 2.27,
        "card": {
            "estimated_low_bytes": 1939462144.0,
            "estimated_high_bytes": 2360239514,
            "measured_peak_bytes": 4985847808.0,
        },
        "note": "The sample was smaller than the largest batch.",
    }
    write(record, "events.jsonl", event)
    assert cli.main(["show", "sample"]) == 0
    text = capsys.readouterr().out
    assert "PyTorch's peak 2.96 GiB against 1.31 GiB estimated (2.27 times)" in text
    assert "the card showed 4.64 GiB against 1.81 GiB to 2.20 GiB estimated" in text
    assert event["note"] in text
    assert cli.main(["show", "sample", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["events"] == [event]


@pytest.mark.parametrize(
    "peak,expected", [(1536 * 1024**2, "1.50 GiB"), (32 * 1024**2, "32.00 MiB"), (None, "unknown")]
)
def test_show_comparison_missing_ratio_and_card(record, capsys, peak, expected):
    write(
        record,
        "events.jsonl",
        {
            "type": "preflight_comparison",
            "estimated_allocator_bytes": None,
            "measured_peak_bytes": peak,
            "allocator_measured_to_estimated_ratio": None,
        },
    )
    assert cli.main(["show", "sample"]) == 0
    text = capsys.readouterr().out
    assert f"PyTorch's peak {expected} against unknown estimated" in text
    assert "times)" not in text and "the card showed" not in text
